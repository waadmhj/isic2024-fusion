import pytest
import torch

from isic.models.networks import FusionNet, ImageClassifier
from isic.xai.attribution import GradCAM, integrated_gradients, last_conv_layer


def _inputs(b=4, n_num=12, cards=(3, 5)):
    return (torch.randn(b, 3, 64, 64), torch.randn(b, n_num),
            torch.stack([torch.randint(0, c, (b,)) for c in cards], dim=1))


def test_image_classifier_forward():
    net = ImageClassifier("resnet18", pretrained=False)
    assert net(torch.randn(2, 3, 64, 64))["logit"].shape == (2,)


@pytest.mark.parametrize("fusion", ["concat", "gated", "film"])
def test_fusion_forward_and_backward(fusion):
    img, xn, xc = _inputs()
    net = FusionNet("resnet18", False, 12, [3, 5], fusion=fusion, embed_dim=32, tab_hidden=32)
    out = net(img, xn, xc)
    for k in ("logit", "logit_img", "logit_tab"):
        assert out[k].shape == (4,)
    assert ("gate" in out) == (fusion == "gated")
    out["logit"].sum().backward()
    assert net.backbone.conv1.weight.grad is not None


@pytest.mark.parametrize("fusion", ["concat", "gated", "film"])
def test_modality_masks_remove_information(fusion):
    torch.manual_seed(0)
    img, xn, xc = _inputs()
    net = FusionNet("resnet18", False, 12, [3, 5], fusion=fusion, embed_dim=32, tab_hidden=32).eval()
    zero, one = torch.zeros(4), torch.ones(4)
    with torch.no_grad():
        f = net.backbone(img)
        no_tab = net.forward_features(f, xn, xc, img_mask=one, tab_mask=zero)["logit"]
        no_tab2 = net.forward_features(f, torch.randn_like(xn), xc, img_mask=one, tab_mask=zero)["logit"]
        no_img = net.forward_features(f, xn, xc, img_mask=zero, tab_mask=one)["logit"]
        no_img2 = net.forward_features(torch.randn_like(f), xn, xc, img_mask=zero, tab_mask=one)["logit"]
    torch.testing.assert_close(no_tab, no_tab2)   # tabular input no longer matters
    torch.testing.assert_close(no_img, no_img2)   # image features no longer matter


def test_integrated_gradients_completeness():
    torch.manual_seed(0)
    mlp = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    x = torch.randn(6)
    attr, gap = integrated_gradients(lambda p: mlp(p).squeeze(1), x, steps=128)
    assert attr.shape == (6,)
    assert gap < 1e-3


def test_gradcam_shape_and_range():
    net = ImageClassifier("resnet18", pretrained=False).eval()
    img = torch.randn(2, 3, 64, 64)
    cam = GradCAM(last_conv_layer(net.backbone))
    maps = cam(lambda: net(img)["logit"], (64, 64))
    cam.remove()
    assert maps.shape == (2, 64, 64)
    assert maps.min() >= 0 and maps.max() <= 1 + 1e-6
