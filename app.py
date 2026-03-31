import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# Load model
model = tf.keras.models.load_model("pneumonia_model.keras")
base_model = model.layers[0]

st.title("Pneumonia Detection AI 🧠")

uploaded_file = st.file_uploader("Upload Chest X-ray", type=["jpg","png","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # preprocess
    img = image.resize((224,224))

    img_array = np.array(img)

    # convert grayscale → RGB (3 channel)
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # prediction
    pred = model.predict(img_array)[0][0]

    if pred > 0.5:
        st.error("PNEUMONIA DETECTED")
    else:
        st.success("NORMAL")

    # -------- GRAD-CAM --------
    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer("out_relu").output
    )

    img_tensor = tf.convert_to_tensor(img_array)

    with tf.GradientTape() as tape:
        conv_outputs = grad_model(img_tensor)

    grads = tape.gradient(conv_outputs, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()

    # overlay
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    heatmap = cv2.resize(heatmap, (img_cv.shape[1], img_cv.shape[0]))
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = heatmap * 0.4 + img_cv

    st.image(superimposed_img.astype('uint8'), caption="Grad-CAM Output 🔥")