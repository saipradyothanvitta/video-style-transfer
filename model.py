import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights

class VGG_Loss(nn.Module):
    def __init__(self):
        super(VGG_Loss, self).__init__()
        # Load pre-trained VGG19 model features
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features.eval()
        
        # Define the layers to use for content and style loss
        self.content_layers_default = {'35': 'conv5_4'}
        self.style_layers_default = {
            '0': 'conv1_1',
            '5': 'conv2_1',
            '10': 'conv3_1',
            '19': 'conv4_1',
            '28': 'conv5_1'
        }
        
        # We only need the part of VGG up to the last layer we use
        self.model = nn.Sequential()
        for name, layer in vgg.named_children():
            self.model.add_module(name, layer)
            if name in self.content_layers_default or name in self.style_layers_default:
                # We will extract features after these layers, so we don't need the rest of VGG
                if name == '35': # Last used layer
                    break

    def get_features(self, image):
        """Passes an image through VGG and returns the features from desired layers."""
        content_features = {}
        style_features = {}
        x = image
        for name, layer in self.model.named_children():
            x = layer(x)
            if name in self.style_layers_default:
                style_features[self.style_layers_default[name]] = x
            if name in self.content_layers_default:
                content_features[self.content_layers_default[name]] = x
        return content_features, style_features

def gram_matrix(tensor):
    """Calculates the Gram Matrix of a given tensor."""
    b, c, h, w = tensor.size()
    features = tensor.view(b, c, h * w)
    features_t = features.transpose(1, 2)
    G = torch.bmm(features, features_t)
    return G.div(c * h * w)

