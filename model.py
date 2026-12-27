"""
model.py

Creates pretrained transfer learning models used in the project.

Supported Models
----------------
- AlexNet
- VGG16
- ResNet18
- ResNet34
- ConvNeXt Tiny
- SE-ResNet50 (timm)

Each model:
    1. Loads ImageNet pretrained weights.
    2. Freezes the backbone.
    3. Replaces the final classifier layer.
"""
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models
import timm


# ==========================================================
# Freeze Backbone
# ==========================================================

def freeze_parameters(model):
    """
    Freeze all model parameters.
    """
    for parameter in model.parameters():
        parameter.requires_grad = False


# ==========================================================
# Replace Classification Head
# ==========================================================

def replace_classifier(model, model_name, num_classes):
    """
    Replace the final classification layer.
    """

    if model_name in ["alexnet", "vgg16"]:

        model.classifier[6] = nn.Linear(
            model.classifier[6].in_features,
            num_classes
        )

    elif model_name in ["resnet18", "resnet34", "seresnet50"]:

        model.fc = nn.Linear(
            model.fc.in_features,
            num_classes
        )

    elif model_name == "convnext_tiny":

        model.classifier[2] = nn.Linear(
            model.classifier[2].in_features,
            num_classes
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return model


# ==========================================================
# Model Factory
# ==========================================================

def get_model(model_name, num_classes):
    """
    Returns a pretrained transfer learning model.

    Parameters
    ----------
    model_name : str

    num_classes : int

    Returns
    -------
    torch.nn.Module
    """

    model_name = model_name.lower()

    # ------------------------------------------------------
    # AlexNet
    # ------------------------------------------------------

    if model_name == "alexnet":

        model = models.alexnet(
            weights=models.AlexNet_Weights.DEFAULT
        )

        freeze_parameters(model)

        model = replace_classifier(
            model,
            model_name,
            num_classes
        )

    # ------------------------------------------------------
    # VGG16
    # ------------------------------------------------------

    elif model_name == "vgg16":

        model = models.vgg16(
            weights=models.VGG16_Weights.DEFAULT
        )

        freeze_parameters(model)

        model = replace_classifier(
            model,
            model_name,
            num_classes
        )

    # ------------------------------------------------------
    # ResNet18
    # ------------------------------------------------------

    elif model_name == "resnet18":

        model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        freeze_parameters(model)

        model = replace_classifier(
            model,
            model_name,
            num_classes
        )

    # ------------------------------------------------------
    # ResNet34
    # ------------------------------------------------------

    elif model_name == "resnet34":

        model = models.resnet34(
            weights=models.ResNet34_Weights.DEFAULT
        )

        freeze_parameters(model)

        model = replace_classifier(
            model,
            model_name,
            num_classes
        )

    # ------------------------------------------------------
    # ConvNeXt Tiny
    # ------------------------------------------------------

    elif model_name == "convnext_tiny":

        model = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.DEFAULT
        )

        freeze_parameters(model)

        model = replace_classifier(
            model,
            model_name,
            num_classes
        )

    # ------------------------------------------------------
    # SE-ResNet50
    # ------------------------------------------------------

    elif model_name == "seresnet50":

        # Create the model architecture without downloading
        # pretrained weights from the internet.
        model = timm.create_model(
            "seresnet50",
            pretrained=False
        )

        # Project root:
        # AIML_final_project/
        project_root = Path(__file__).resolve().parents[1]

        weights_path = (
                project_root
                / "pretrained_weights"
                / "seresnet50_a1_0-ffa00869.pth"
        )

        if not weights_path.exists():
            raise FileNotFoundError(
                "\nSE-ResNet50 pretrained weights were not found.\n"
                f"Expected location:\n{weights_path}\n"
            )

        print(
            "\nLoading local pretrained "
            "SE-ResNet50 weights..."
        )

        checkpoint = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint,
            strict=True,
        )

        print(
            "✓ Local SE-ResNet50 pretrained "
            "weights loaded."
        )

        # Freeze pretrained backbone.
        freeze_parameters(model)

        # Replace the ImageNet 1000-class layer with
        # the classifier for the current dataset.
        model = replace_classifier(
            model,
            model_name,
            num_classes
        )



    # ------------------------------------------------------

    else:

        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Supported models are:\n"
            f"alexnet\n"
            f"vgg16\n"
            f"resnet18\n"
            f"resnet34\n"
            f"convnext_tiny\n"
            f"seresnet50"
        )

    return model
