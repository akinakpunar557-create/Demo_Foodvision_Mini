### 1. Imports and class names setup ###
import streamlit as st
import torch
from PIL import Image
from timeit import default_timer as timer
from typing import Tuple, Dict

from model import create_effnetb2_model

# Setup class names
class_names = ['pizza', 'steak', 'sushi']

# Example images (forward slashes so this works on Linux deploy servers too)
example_images = [
    "static/592799.jpg",
    "static/2582289.jpg",
    "static/3622237.jpg",
]

### 2. Model and transforms preparation ###

@st.cache_resource
def load_model():
    """Load the model once and cache it across reruns/interactions."""
    model, transforms = create_effnetb2_model(num_classes=3)

    model.load_state_dict(
        torch.load(
            f="09_pretrained_effnetb2_feature_extractor_pizza_steak_sushi_20_percent.pth",
            map_location=torch.device("cpu"),  # load the model to the CPU
        )
    )
    model.eval()
    return model, transforms

effnetb2, effnetb2_transforms = load_model()

### 3. Predict function ###

def predict(img: Image.Image) -> Tuple[Dict, float]:
    # Start a timer
    start_time = timer()

    # Transform the input image for use with EffNetB2
    img_tensor = effnetb2_transforms(img).unsqueeze(0)  # add batch dimension

    # Make prediction (model is already in eval mode from load_model)
    with torch.inference_mode():
        pred_probs = torch.softmax(effnetb2(img_tensor), dim=1)

    # Create a prediction label and prediction probability dictionary
    pred_labels_and_probs = {
        class_names[i]: float(pred_probs[0][i]) for i in range(len(class_names))
    }

    # Calculate pred time
    end_time = timer()
    pred_time = round(end_time - start_time, 4)

    return pred_labels_and_probs, pred_time


### 4. Streamlit app ###

st.title("FoodVision Mini 🍕🥩🍣")
st.write(
    "An [EfficientNetB2 feature extractor]"
    "(https://pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b2.html#torchvision.models.efficientnet_b2) "
    "computer vision model to classify images as pizza, steak or sushi."
)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

st.write("**Or try an example:**")

# Track which image to run a prediction on: an upload takes priority over
# an example click, since the user just took a deliberate new action.
if "selected_example" not in st.session_state:
    st.session_state.selected_example = None

example_cols = st.columns(len(example_images))
for col, example_path in zip(example_cols, example_images):
    with col:
        st.image(example_path, use_column_width=True)
        if st.button("Use this image", key=example_path):
            st.session_state.selected_example = example_path

# Decide which image (if any) to predict on
img = None
caption = None
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    caption = "Uploaded image"
    st.session_state.selected_example = None  # new upload overrides any example pick
elif st.session_state.selected_example is not None:
    img = Image.open(st.session_state.selected_example).convert("RGB")
    caption = f"Example: {st.session_state.selected_example}"

if img is not None:
    st.image(img, caption=caption, use_column_width=True)

    with st.spinner("Predicting..."):
        pred_labels_and_probs, pred_time = predict(img)

    st.subheader("Predictions")
    # Sort so the most likely class shows first
    for label, prob in sorted(
        pred_labels_and_probs.items(), key=lambda x: x[1], reverse=True
    ):
        st.write(f"**{label}**: {prob:.4f}")

    st.write(f"Prediction time: {pred_time} seconds")
else:
    st.info("Upload an image or pick an example above to get a prediction.")