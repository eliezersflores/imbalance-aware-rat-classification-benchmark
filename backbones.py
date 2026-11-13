'''
Developed by Prof. Eliezer Soares Flores
(https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao)

Contact:
eliezersflores@gmail.com

Description:
Registry of the ImageNet-pretrained convolutional backbones compared in this
work. Every entry provides the Keras constructor and the preprocessing
function that the corresponding family expects, so that the rest of the
pipeline is backbone-agnostic: train.py, test.py and profile_backbones.py only
ever refer to a backbone through its key in BACKBONES.

All backbones take 224x224x3 inputs in the [0, 255] range, which is what
PerCropMinMax (see common.py) produces. The per-family preprocess_input is
applied afterwards and is a no-op for the families that carry their own
normalization inside the graph (MobileNetV3, EfficientNet, EfficientNetV2 and
ConvNeXt).

The selection follows the scope of the paper. The first six entries are
lightweight, edge-oriented architectures, which are the ones of practical
interest for large-scale spectrum monitoring. The last two are substantially
heavier models included as reference points, to quantify how much accuracy, if
any, is given up by staying in the lightweight regime.
'''

from keras import applications as A

# BACKBONE REGISTRY
#
# Each value is a dict with:
#   'ctor'       : callable returning the headless backbone
#   'preprocess' : the preprocessing function of the family
#   'family'     : grouping used in the result tables
#   'label'      : name as it appears in the paper
#
# 'lightweight' marks the edge-oriented regime; 'reference' marks the heavy
# models included only for comparison.

BACKBONES = {
    'mobilenetv2': {
        'ctor': A.MobileNetV2,
        'preprocess': A.mobilenet_v2.preprocess_input,
        'family': 'lightweight',
        'label': 'MobileNetV2',
    },
    'mobilenetv3_small': {
        'ctor': A.MobileNetV3Small,
        'preprocess': A.mobilenet_v3.preprocess_input,
        'family': 'lightweight',
        'label': 'MobileNetV3-Small',
    },
    'mobilenetv3_large': {
        'ctor': A.MobileNetV3Large,
        'preprocess': A.mobilenet_v3.preprocess_input,
        'family': 'lightweight',
        'label': 'MobileNetV3-Large',
    },
    'efficientnet_b0': {
        'ctor': A.EfficientNetB0,
        'preprocess': A.efficientnet.preprocess_input,
        'family': 'lightweight',
        'label': 'EfficientNet-B0',
    },
    'efficientnetv2_b0': {
        'ctor': A.EfficientNetV2B0,
        'preprocess': A.efficientnet_v2.preprocess_input,
        'family': 'lightweight',
        'label': 'EfficientNetV2-B0',
    },
    'nasnet_mobile': {
        'ctor': A.NASNetMobile,
        'preprocess': A.nasnet.preprocess_input,
        'family': 'lightweight',
        'label': 'NASNet-Mobile',
    },
    'resnet50': {
        'ctor': A.ResNet50,
        'preprocess': A.resnet.preprocess_input,
        'family': 'reference',
        'label': 'ResNet-50',
    },
    'convnext_tiny': {
        'ctor': A.ConvNeXtTiny,
        'preprocess': A.convnext.preprocess_input,
        'family': 'reference',
        'label': 'ConvNeXt-Tiny',
    },
}

# Order used in every table and figure of the paper: lightweight models first,
# reference models last, each group in increasing order of capacity.
BACKBONE_ORDER = [
    'mobilenetv3_small',
    'mobilenetv3_large',
    'mobilenetv2',
    'nasnet_mobile',
    'efficientnet_b0',
    'efficientnetv2_b0',
    'resnet50',
    'convnext_tiny',
]


def build_backbone(name, img_size):
    '''Instantiates a headless, frozen backbone by registry key.'''
    if name not in BACKBONES:
        raise ValueError(
            f'Unknown backbone {name!r}. '
            f'Available: {", ".join(sorted(BACKBONES))}'
        )

    spec = BACKBONES[name]

    backbone = spec['ctor'](
        include_top=False,
        weights='imagenet',
        input_shape=(img_size[0], img_size[1], 3),
    )
    backbone.trainable = False

    return backbone, spec['preprocess']
