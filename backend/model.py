import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.applications import mobilenet_v2
from tensorflow.keras.models import Model

# Classes: 0: Fresh, 1: Rotten
CLASSES = ["Fresh", "Rotten"]

def get_model(weights=None, num_classes=2):
    """
    Returns a MobileNetV2 based model for freshness detection.
    """
    base_model = mobilenet_v2.MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze the base model for initial training/demo logic
    base_model.trainable = False
    
    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    predictions = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    if weights:
        model.load_weights(weights)
        
    return model

def preprocess_image(img_path):
    """
    Prepares an image for MobileNetV2.
    """
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return mobilenet_v2.preprocess_input(img_array)

def get_gradcam_heatmap(model, img_array, last_conv_layer_name="out_relu"):
    """
    Generates Grad-CAM heatmap for the top predicted class.
    """
    # 1. Create a model that maps the input image to the activations of the last conv layer
    # as well as the output predictions
    grad_model = Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    # 2. Compute the gradient of the top predicted class for our input image
    # with respect to the activations of the last conv layer
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        class_channel = preds[:, tf.argmax(preds[0])]

    # 3. This is the gradient of the output neuron (top predicted or chosen)
    # with regard to the output feature map of the last conv layer
    grads = tape.gradient(class_channel, last_conv_layer_output)

    # 4. This is a vector where each entry is the mean intensity of the gradient
    # over a specific feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # 5. We multiply each channel in the feature map array
    # by "how important this channel is" with regard to the top predicted class
    # then sum all the channels to obtain the heatmap class activation
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # 6. For visualization purposes, we will also normalize the heatmap between 0 & 1
    # We apply RELU to the heatmap (positive intensity only)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def save_gradcam(img_path, heatmap, cam_path, alpha=0.4):
    """
    Overlays heatmap on original image and saves it.
    """
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    
    # Rescale heatmap to a range 0-255
    heatmap = np.uint8(255 * heatmap)

    # Use jet colormap to colorize heatmap
    jet = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Superimpose the heatmap on original image
    superimposed_img = jet * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

    cv2.imwrite(cam_path, superimposed_img)
    return cam_path
