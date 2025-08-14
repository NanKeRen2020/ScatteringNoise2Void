#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):

    def __init__(self, 
        in_channels=1, 
        out_channels=2, 
        depth=5, 
        n_filters_at_firstlayer=6, 
        padding=False, 
        batch_norm=False, 
        up_mode='upconv',):

        """
        Implementation of
        U-Net: Convolutional Networks for Biomedical Image Segmentation(Ronneberger et al., 2015)
        https://arxiv.org/abs/1505.04597

        Args:
            in_channels (int): number of input channels
            out_channels (int): number of output channels
            depth (int): depth of the network
            n_filters_at_firstlayer (int): number of filters in the first layer is 2**n_filters_at_firstlayer
                default is 6 => 2**6 = 64
            padding (bool): if True, apply padding such that the input shape
                            is the same as the output.
                            This may introduce artifacts
            batch_norm (bool): Use BatchNorm after layers with an
                                activation function
            up_mode (str): one of 'upconv' or 'upsample'.
                            'upconv' will use transposed convolutions for
                            learned upsampling.
                            'upsample' will use bilinear upsampling.
        """
        super(UNet, self).__init__()

        assert up_mode in ('upconv', 'upsample')

        self.padding = padding
        self.depth = depth
        prev_channels = in_channels

        #make down sample layers
        self.down_path = nn.ModuleList()
        for i in range(depth):
            self.down_path.append(
                UNetConvBlock(prev_channels, 2 ** (n_filters_at_firstlayer + i), padding, batch_norm)
            )
            prev_channels = 2 ** (n_filters_at_firstlayer + i)
		
        #make up sample layers
        self.up_path = nn.ModuleList()
        for i in reversed(range(depth - 1)):
            self.up_path.append(
                UNetUpBlock(prev_channels, 2 ** (n_filters_at_firstlayer + i), up_mode, padding, batch_norm)
            )
            prev_channels = 2 ** (n_filters_at_firstlayer + i)
		
        self.last = nn.Conv2d(prev_channels, out_channels, kernel_size=1)

    def forward(self, x):
        blocks = []
        for i, down in enumerate(self.down_path):
            x = down(x)
            if i != len(self.down_path) - 1:
                blocks.append(x)
                x = F.max_pool2d(x, 2)

        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1])

        return self.last(x)


class UNetConvBlock(nn.Module):
    def __init__(self, in_size, out_size, padding, batch_norm):
        super(UNetConvBlock, self).__init__()
        block = []

        block.append(nn.Conv2d(in_size, out_size, kernel_size=3, padding=int(padding)))
        block.append(nn.ReLU())
        if batch_norm:
            block.append(nn.BatchNorm2d(out_size))

        block.append(nn.Conv2d(out_size, out_size, kernel_size=3, padding=int(padding)))
        block.append(nn.ReLU())
        if batch_norm:
            block.append(nn.BatchNorm2d(out_size))

        self.block = nn.Sequential(*block)

    def forward(self, x):
        out = self.block(x)
        return out


class UNetUpBlock(nn.Module):
    def __init__(self, in_size, out_size, up_mode, padding, batch_norm):
        super(UNetUpBlock, self).__init__()
        if up_mode == 'upconv':
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2)
        elif up_mode == 'upsample':
            self.up = nn.Sequential(
                nn.Upsample(mode='bilinear', scale_factor=2,align_corners=True),
                nn.Conv2d(in_size, out_size, kernel_size=1),
            )
            
        self.conv_block = UNetConvBlock(in_size, out_size, padding, batch_norm)

    def center_crop(self, layer, target_size):
        _, _, layer_height, layer_width = layer.size()
        diff_y = (layer_height - target_size[0]) // 2
        diff_x = (layer_width - target_size[1]) // 2
        return layer[:, :, diff_y : (diff_y + target_size[0]), diff_x : (diff_x + target_size[1])]

    def forward(self, x, bridge):
        up = self.up(x)
        crop1 = self.center_crop(bridge, up.shape[2:])
        out = torch.cat([up, crop1], 1)
        out = self.conv_block(out)

        return out





class UNetScatteringDynamic(nn.Module):
    
    def __init__(self, in_channel, out_channel):
        super(UNetScatteringDynamic, self).__init__()

        self.order = 1
        Shape=(64, 80)

        # self.project1 = nn.Conv2d(wavelet_scattering_size(1, order), 16, kernel_size=1, stride=1, padding=0, bias=False)

        # self.project2 = nn.Conv2d(wavelet_scattering_size(2, order), 32, kernel_size=1, stride=1, padding=0, bias=False)

        # self.project3 = nn.Conv2d(wavelet_scattering_size(3, order), 128, kernel_size=1, stride=1, padding=0, bias=False)

        encoder1_size = wavelet_scattering_size(1, self.order)*in_channel
        encoder2_size = wavelet_scattering_size(2, self.order)*in_channel
        encoder3_size = wavelet_scattering_size(3, self.order)*in_channel
       
        self.istc1 = ISTC(encoder3_size, dictionary_size=encoder3_size*8, n_iterations=12,
            lambda_0=0.3, lambda_star=0.05, lambda_star_lb=0.05,
            grad_lambda_star=True, epsilon_lambda_0=1.0,
            output_rec=True, use_W=False)

        self.istc2 = ISTC(encoder2_size, dictionary_size=encoder2_size*8, n_iterations=12,
            lambda_0=0.3, lambda_star=0.05, lambda_star_lb=0.05,
            grad_lambda_star=True, epsilon_lambda_0=1.0,
            output_rec=True, use_W=False)

        self.istc3 = ISTC(encoder1_size, dictionary_size=encoder1_size*8, n_iterations=12,
            lambda_0=0.3, lambda_star=0.05, lambda_star_lb=0.05,
            grad_lambda_star=True, epsilon_lambda_0=1.0,
            output_rec=True, use_W=False)

        # self.dconv_down1 = double_conv(3, 64)
        # self.dconv_down2 = double_conv(64, 128)
        # self.dconv_down3 = double_conv(128, 256)
        # self.dconv_down4 = double_conv(256, 512)        

        self.maxpool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)        
        
        self.dconv_up3 = double_conv(encoder2_size + encoder3_size, 128)
        self.dconv_up2 = double_conv(encoder1_size + 128, 64)
        # self.dconv_up1 = double_conv(128, 64)
        
        self.conv_last = nn.Conv2d(64, out_channel, 1)

        self.encoder1 = None
        self.encoder2 = None
        self.encoder3 = None

        
    def forward(self, x):
        # conv1 = self.dconv_down1(x)
        # x = self.maxpool(conv1)

        # conv2 = self.dconv_down2(x)
        # x = self.maxpool(conv2)
        
        # conv3 = self.dconv_down3(x)
        # x = self.maxpool(conv3)   
        
        # x = self.dconv_down4(x)
        x = x.contiguous()
        shape_size = [x.shape[2], x.shape[3]]
        if self.encoder1 is None: 
            self.encoder1 = ScatteringTorch2D_wph(J=1, shape=shape_size, L=8, A=4, max_order=self.order,
                                                backend='torch_skcuda')
            self.encoder1 = nn.Sequential(self.encoder1, nn.Flatten(1, 2)).to('cuda')

        if self.encoder2 is None: 

            self.encoder2 = ScatteringTorch2D_wph(J=2, shape=shape_size, L=8, A=4, max_order=self.order,
                                                backend='torch_skcuda')
            self.encoder2 = nn.Sequential(self.encoder2, nn.Flatten(1, 2)).to('cuda')

        if self.encoder3 is None: 

            self.encoder3 = ScatteringTorch2D_wph(J=3, shape=shape_size, L=8, A=4, max_order=self.order,
                                                backend='torch_skcuda')
            self.encoder3 = nn.Sequential(self.encoder3, nn.Flatten(1, 2)).to('cuda')



        e1 = self.encoder1(x) 
        # e1 = self.project1(e1) # [B,16,32,48]
        # e1 = self.istc1(e1)

        e2 = self.encoder2(x) 
        # e2 = self.project2(e2) # [B,32,16,24]
        # e2 = self.istc2(e2)

        e3 = self.encoder3(x) 
        # e3 = self.project3(e3) # [B,64,8,12]
        # e3 = self.istc3(e3)

        x = self.upsample(e3)        
        x = torch.cat([x, e2], dim=1)
        
        x = self.dconv_up3(x)
        x = self.upsample(x)        
        x = torch.cat([x, e1], dim=1)       

        x = self.dconv_up2(x)
        x = self.upsample(x)        
        # x = torch.cat([x, conv1], dim=1)   
        
        # x = self.dconv_up1(x)
        
        out = self.conv_last(x)
        
        return out

