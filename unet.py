import torch
import torch.nn as nn


def _norm2d(norm_type: str, num_features: int) -> nn.Module:
    if norm_type == "instancenorm":
        return nn.InstanceNorm2d(num_features, affine=True)
    return nn.BatchNorm2d(num_features)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p, norm_type="batchnorm"):
        super(ConvBlock, self).__init__()
        self.conv_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            _norm2d(norm_type, out_channels),
            nn.LeakyReLU(),
            nn.Dropout(dropout_p),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            _norm2d(norm_type, out_channels),
            nn.LeakyReLU(),
        )

    def forward(self, x):
        return self.conv_conv(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p, norm_type="batchnorm"):
        super(DownBlock, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBlock(in_channels, out_channels, dropout_p, norm_type),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels1,
        in_channels2,
        out_channels,
        dropout_p,
        bilinear=True,
        norm_type="batchnorm",
    ):
        super(UpBlock, self).__init__()
        self.bilinear = bilinear
        if bilinear:
            self.conv1x1 = nn.Conv2d(in_channels1, in_channels2, kernel_size=1)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels1, in_channels2, kernel_size=2, stride=2
            )
        self.conv = ConvBlock(in_channels2 * 2, out_channels, dropout_p, norm_type)

    def forward(self, x1, x2):
        if self.bilinear:
            x1 = self.conv1x1(x1)
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, params):
        super(Encoder, self).__init__()
        self.params = params
        self.in_chns = self.params["in_chns"]
        self.ft_chns = self.params["feature_chns"]
        self.n_class = self.params["class_num"]
        self.bilinear = self.params["bilinear"]
        self.dropout = self.params["dropout"]
        self.norm_type = self.params.get("norm_type", "batchnorm")
        assert len(self.ft_chns) == 5
        self.in_conv = ConvBlock(
            self.in_chns, self.ft_chns[0], self.dropout[0], self.norm_type
        )
        self.down1 = DownBlock(
            self.ft_chns[0], self.ft_chns[1], self.dropout[1], self.norm_type
        )
        self.down2 = DownBlock(
            self.ft_chns[1], self.ft_chns[2], self.dropout[2], self.norm_type
        )
        self.down3 = DownBlock(
            self.ft_chns[2], self.ft_chns[3], self.dropout[3], self.norm_type
        )
        self.down4 = DownBlock(
            self.ft_chns[3], self.ft_chns[4], self.dropout[4], self.norm_type
        )

    def forward(self, x):
        x0 = self.in_conv(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        return [x0, x1, x2, x3, x4]


class UNetBottleneck(nn.Module):
    def __init__(self, channels, norm_type="batchnorm", dropout=0.0, use_conv=False):
        super().__init__()
        if use_conv:
            self.block = ConvBlock(channels, channels, dropout, norm_type)
        else:
            self.block = nn.Identity()

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self, params):
        super(Decoder, self).__init__()
        self.params = params
        self.in_chns = self.params["in_chns"]
        self.ft_chns = self.params["feature_chns"]
        self.n_class = self.params["class_num"]
        self.bilinear = self.params["bilinear"]
        self.norm_type = self.params.get("norm_type", "batchnorm")
        assert len(self.ft_chns) == 5

        self.up1 = UpBlock(
            self.ft_chns[4],
            self.ft_chns[3],
            self.ft_chns[3],
            dropout_p=0.0,
            norm_type=self.norm_type,
        )
        self.up2 = UpBlock(
            self.ft_chns[3],
            self.ft_chns[2],
            self.ft_chns[2],
            dropout_p=0.0,
            norm_type=self.norm_type,
        )
        self.up3 = UpBlock(
            self.ft_chns[2],
            self.ft_chns[1],
            self.ft_chns[1],
            dropout_p=0.0,
            norm_type=self.norm_type,
        )
        self.up4 = UpBlock(
            self.ft_chns[1],
            self.ft_chns[0],
            self.ft_chns[0],
            dropout_p=0.0,
            norm_type=self.norm_type,
        )

        self.out_conv = nn.Conv2d(
            self.ft_chns[0], self.n_class, kernel_size=3, padding=1
        )

    def forward(self, features, bottleneck=None):
        if bottleneck is None:
            if not isinstance(features, (list, tuple)) or len(features) != 5:
                raise ValueError(
                    "Decoder expects 5 feature maps when bottleneck is not provided."
                )
            x0, x1, x2, x3, x4 = features
        else:
            if not isinstance(features, (list, tuple)) or len(features) != 4:
                raise ValueError(
                    "Decoder expects 4 skip features when a bottleneck tensor is provided."
                )
            x0, x1, x2, x3 = features
            x4 = bottleneck

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        return self.out_conv(x)


class UNet(nn.Module):
    def __init__(self, in_chns, class_num, norm_type="batchnorm"):
        super(UNet, self).__init__()

        params = {
            "in_chns": in_chns,
            "feature_chns": [16, 32, 64, 128, 256],
            "dropout": [0.05, 0.1, 0.2, 0.3, 0.5],
            "class_num": class_num,
            "bilinear": False,
            "acti_func": "relu",
            "norm_type": norm_type,
        }

        self.encoder = Encoder(params)
        self.bottleneck_block = UNetBottleneck(
            channels=params["feature_chns"][-1],
            norm_type=norm_type,
            dropout=params["dropout"][-1],
            use_conv=False,
        )
        self.decoder = Decoder(params)

    def encode(self, x):
        features = self.encoder(x)
        return features[:-1], features[-1]

    def bottleneck_forward(self, x):
        return self.bottleneck_block(x)

    def decode(self, bottleneck_tensor, skip_features):
        return self.decoder(skip_features, bottleneck_tensor)

    def forward(self, x, return_intermediate=False):
        skip_features, bottleneck_input = self.encode(x)
        bottleneck_output = self.bottleneck_forward(bottleneck_input)
        logits = self.decode(bottleneck_output, skip_features)
        if return_intermediate:
            return logits, {
                "skip_features": skip_features,
                "bottleneck_input": bottleneck_input,
                "bottleneck_output": bottleneck_output,
            }
        return logits
