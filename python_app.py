# pip install streamlit
import streamlit as st
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.io import decode_image
from PIL import Image
from torchvision.transforms import ToTensor
import torch
# bring in model and all
weights = ResNet50_Weights.DEFAULT
transforms = weights.transforms()
model = resnet50(weights=weights)

st.header('Generalization of Hot Dog not Hot Dog')

st.write('This project uses ResNet50')

image = st.file_uploader('Upload A Picture')
if image is not None:   
    st.image(image)
    image = Image.open(image)
    t = ToTensor()
    image = t(image)

    transformed_image = transforms(image[:, :, :])

#pass it through the model
    prediction = model(transformed_image.unsqueeze(0))
    pred_val = torch.argmax(prediction)
#st.write(pred_val)
    st.write(weights.meta['categories'][pred_val])
