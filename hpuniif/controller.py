from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.unets.unet_2d_blocks import (
    Attention,
    ResnetBlock2D,
    UNetMidBlock2D,
    get_down_block,
)
from torch import nn

stablesr_config = {
    "in_channels": 4,
    "model_channels": 256,
    "out_channels": 256,
    "num_res_blocks": 2,
    "dropout": 0,
    "channel_mult": (1, 1, 2, 2),
    "downsample_type": "conv",
    "num_heads": 4,
    "down_block_types": (
        "AttnDownBlock2D",
        "AttnDownBlock2D",
        "AttnDownBlock2D",
        "DownBlock2D",
    ),
}


class Controller(nn.Module):
    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        dropout,
        channel_mult,
        downsample_type,
        num_heads,
        down_block_types,
    ) -> None:
        super().__init__()

        # text
        self.text_embed_dim = 1024

        # time
        time_embed_dim = model_channels * 4
        self.time_proj = Timesteps(model_channels, True, 0)
        self.time_embedding = TimestepEmbedding(
            model_channels, time_embed_dim, act_fn="silu"
        )

        # down
        self.conv_in = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)
        self.down_blocks = nn.ModuleList([])
        input_block_chans = []

        _output_channel = model_channels
        for i, down_block_type in enumerate(down_block_types):
            input_channel = _output_channel
            _output_channel = model_channels * channel_mult[i]
            is_final_block = i == len(channel_mult) - 1
            down_block = get_down_block(
                # shared args
                down_block_type,
                num_layers=num_res_blocks,
                in_channels=input_channel,
                out_channels=_output_channel,
                temb_channels=time_embed_dim,
                dropout=dropout,
                add_downsample=not is_final_block,
                resnet_eps=1e-5,
                resnet_act_fn="silu",
                resnet_groups=32,
                downsample_padding=1,
                # attn args
                attention_head_dim=_output_channel // num_heads,
                downsample_type=downsample_type,
                # cross attn args
                transformer_layers_per_block=1,
                cross_attention_dim=self.text_embed_dim,
                num_attention_heads=num_heads,
                dual_cross_attention=False,
                use_linear_projection=True,
                only_cross_attention=False,
                upcast_attention=False,
            )

            self.down_blocks.append(down_block)
            input_block_chans.append(_output_channel)

        # mid
        self.middle_block = UNetMidBlock2D(
            in_channels=_output_channel,
            temb_channels=time_embed_dim,
            dropout=dropout,
            resnet_eps=1e-5,
            resnet_act_fn="silu",
            resnet_groups=32,
            attention_head_dim=_output_channel // num_heads,
        )

        # feature transform
        self.fea_tran = nn.ModuleList([])
        for i in range(len(input_block_chans)):
            self.fea_tran.append(
                ResnetBlock2D(
                    in_channels=input_block_chans[i],
                    out_channels=out_channels,
                    dropout=dropout,
                    temb_channels=time_embed_dim,
                    groups=32,
                    eps=1e-5,
                    non_linearity="silu",
                )
            )

        # Preserve the original controller initialization before checkpoint loading.
        for module in self.modules():
            if isinstance(module, ResnetBlock2D):
                nn.init.zeros_(module.conv2.weight)
                nn.init.zeros_(module.conv2.bias)
            elif isinstance(module, Attention):
                nn.init.zeros_(module.to_out[0].weight)
                nn.init.zeros_(module.to_out[0].bias)

    def forward(self, x, timesteps):
        emb = self.time_embedding(self.time_proj(timesteps))

        result_list = []
        # down
        hidden = self.conv_in(x)
        for module in self.down_blocks:
            hidden, output = module(hidden, emb)
            result_list.append(output[-2])
        # mid
        hidden = self.middle_block(hidden, emb)
        result_list[-1] = hidden  # replace the last one

        # post process controller features
        results = {}
        for i in range(len(result_list)):
            results[result_list[i].size(-1)] = self.fea_tran[i](
                result_list[i].contiguous(), emb
            )

        return results
