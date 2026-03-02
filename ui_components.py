"""
ui_components.py
Gradio UI components and example generation.
"""

from typing import List


def create_examples() -> List[List[str]]:
    """Generate example questions for the UI"""
    return [
        ["What is the main subject of this image?"],
        ["What colors are prominent in the image?"],
        ["Describe what you see in this image"],
        ["How many people are in the image?"],
        ["What is the setting or location?"],
        ["What objects can you identify?"],
        ["What is the mood or atmosphere?"],
        ["Is this indoors or outdoors?"],
    ]


def get_custom_css() -> str:
    """Return custom CSS styling for the UI"""
    return """
    .output-box {
        font-size: 16px !important;
        font-weight: 500;
    }
    .confidence-box {
        font-weight: 600;
    }
    .description-box {
        background-color: #f0f8ff;
        border: 1px solid #b0d4f1;
        font-style: italic;
    }
    """
