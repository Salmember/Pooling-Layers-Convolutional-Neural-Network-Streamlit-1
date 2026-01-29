# app.py
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import matplotlib.pyplot as plt
from PIL import Image
import io
import base64
import cv2

# Page configuration
st.set_page_config(
    page_title="CNN Pooling Layer Visualizer",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for orange theme
def set_custom_css():
    st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    
    .stButton>button {
        background-color: #FF6B35;
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 4px;
    }
    
    .stButton>button:hover {
        background-color: #E55A2B;
        color: white;
    }
    
    .stSelectbox, .stSlider, .stRadio {
        margin-bottom: 1rem;
    }
    
    .pooling-card {
        background-color: #FFF3E0;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #FF6B35;
        margin: 1rem 0;
    }
    
    .tensor-shape {
        background-color: #FFE0B2;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        font-family: monospace;
        margin: 0.5rem 0;
    }
    
    h1, h2, h3 {
        color: #FF6B35;
    }
    
    .feature-map {
        border: 2px solid #FF6B35;
        border-radius: 8px;
        padding: 10px;
        margin: 10px 0;
    }
    
    .comparison-container {
        background-color: #FFF8E1;
        padding: 20px;
        border-radius: 10px;
        margin: 20px 0;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #FFE0B2;
        border-radius: 4px 4px 0px 0px;
        padding: 10px 16px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #FF6B35;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

set_custom_css()

# Title and description
st.title("🧠 CNN Pooling Layer Visualizer")
st.markdown("""
<div class="pooling-card">
This interactive demo visualizes how <strong>Pooling Layers</strong> work in Convolutional Neural Networks (CNNs). 
Upload an image and see how different pooling operations affect feature maps!
</div>
""", unsafe_allow_html=True)

# Sidebar controls
st.sidebar.title("⚙️ Pooling Controls")
st.sidebar.markdown("---")

# Pooling type selection
pooling_type = st.sidebar.radio(
    "**Pooling Type**",
    ["Max Pooling", "Average Pooling"],
    help="Max Pooling selects the maximum value, Average Pooling computes the average"
)

# Pool size selection
pool_size_options = {"2×2": 2, "3×3": 3, "4×4": 4}
pool_size_str = st.sidebar.selectbox(
    "**Pool Size**",
    list(pool_size_options.keys()),
    index=0
)
pool_size = pool_size_options[pool_size_str]

# Stride selection
stride = st.sidebar.radio(
    "**Stride**",
    [1, 2],
    help="Step size of the pooling window"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 CNN Architecture")
st.sidebar.code(f"""
Input: 128×128×3
Conv2D: 32 filters (3×3)
Pooling: {pooling_type}
Pool Size: {pool_size_str}
Stride: {stride}
""")

# Educational content expanders
with st.expander("📚 Learn About Pooling Layers", expanded=True):
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### What is Pooling?")
        st.markdown("""
        Pooling layers **downsample** feature maps while retaining important information.
        
        **Key purposes:**
        - Reduce spatial dimensions (width & height)
        - Decrease computational complexity
        - Introduce translation invariance
        - Control overfitting
        
        Think of pooling as **summarizing** a neighborhood of pixels!
        """)
    
    with col2:
        st.markdown("### Real-world Analogy")
        st.markdown("""
        Imagine looking at a detailed map:
        
        🔍 **Before Pooling:** You see every street and building
        
        🗺️ **After Pooling:** You see neighborhoods and districts
        
        The overall structure remains, but you lose fine details while keeping the big picture!
        """)

# File uploader
st.subheader("📁 Upload Your Image")
uploaded_file = st.file_uploader(
    "Choose an image file (PNG, JPG, JPEG)",
    type=["png", "jpg", "jpeg"],
    help="Upload any image to visualize pooling effects"
)

# Default image
default_image_path = "https://raw.githubusercontent.com/tensorflow/docs/master/site/en/tutorials/images/cat.png"

if uploaded_file is not None:
    # Load uploaded image
    image = Image.open(uploaded_file)
else:
    # Load default image
    import requests
    response = requests.get(default_image_path)
    image = Image.open(io.BytesIO(response.content))

# Display original image
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.image(image, caption="Original Image", width=300)

# Preprocess image
def preprocess_image(image):
    # Resize to 128x128
    image = image.resize((128, 128))
    # Convert to array and normalize
    img_array = np.array(image) / 255.0
    
    # Handle grayscale images
    if len(img_array.shape) == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = img_array[:, :, :3]
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Process image
img_array = preprocess_image(image)

# Create CNN model
def create_model(pooling_type, pool_size, stride):
    inputs = layers.Input(shape=(128, 128, 3))
    
    # Conv2D layer
    x = layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        padding='same',
        activation='relu'
    )(inputs)
    
    # Pooling layer
    if pooling_type == "Max Pooling":
        x = layers.MaxPooling2D(
            pool_size=(pool_size, pool_size),
            strides=stride,
            padding='same'
        )(x)
    else:  # Average Pooling
        x = layers.AveragePooling2D(
            pool_size=(pool_size, pool_size),
            strides=stride,
            padding='same'
        )(x)
    
    model = Model(inputs=inputs, outputs=x)
    return model

# Build model
model = create_model(pooling_type, pool_size, stride)

# Get intermediate conv layer output (before pooling)
conv_model = Model(
    inputs=model.input,
    outputs=model.layers[1].output  # Conv2D layer
)

# Get feature maps
with st.spinner('Processing image...'):
    conv_output = conv_model.predict(img_array)
    pooled_output = model.predict(img_array)

# Display results
st.markdown("---")
st.subheader("🔬 Feature Maps Visualization")

# Create tabs for better organization
tab1, tab2, tab3 = st.tabs(["🎯 Selected Pooling", "⚖️ Comparison", "📊 Tensor Shapes"])

with tab1:
    st.markdown(f"### {pooling_type} Results")
    
    # Display tensor shapes
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Before Pooling")
        st.markdown(f'<div class="tensor-shape">Shape: {conv_output.shape[1:]}<br>'
                   f'Height: {conv_output.shape[1]}, Width: {conv_output.shape[2]}, '
                   f'Channels: {conv_output.shape[3]}</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown("#### After Pooling")
        st.markdown(f'<div class="tensor-shape">Shape: {pooled_output.shape[1:]}<br>'
                   f'Height: {pooled_output.shape[1]}, Width: {pooled_output.shape[2]}, '
                   f'Channels: {pooled_output.shape[3]}</div>', unsafe_allow_html=True)
    
    # Visualize feature maps
    st.markdown("### 📊 Feature Maps Visualization")
    
    # Select specific channels to display
    channel_indices = st.multiselect(
        "Select channels to display:",
        options=list(range(32)),
        default=[0, 1, 2, 3],
        max_selections=8,
        help="Select up to 8 feature map channels to visualize"
    )
    
    if channel_indices:
        num_channels = len(channel_indices)
        cols_per_row = 4
        rows = (num_channels + cols_per_row - 1) // cols_per_row
        
        # Before pooling
        st.markdown("#### 🟡 Before Pooling (After Conv2D)")
        fig, axes = plt.subplots(rows, cols_per_row, figsize=(15, 3*rows))
        axes = axes.flatten() if rows > 1 else [axes]
        
        for idx, channel_idx in enumerate(channel_indices):
            if idx < len(axes):
                feature_map = conv_output[0, :, :, channel_idx]
                axes[idx].imshow(feature_map, cmap='viridis')
                axes[idx].set_title(f"Channel {channel_idx}")
                axes[idx].axis('off')
        
        for idx in range(len(channel_indices), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # After pooling
        st.markdown(f"#### 🟠 After {pooling_type}")
        fig2, axes2 = plt.subplots(rows, cols_per_row, figsize=(15, 3*rows))
        axes2 = axes2.flatten() if rows > 1 else [axes2]
        
        for idx, channel_idx in enumerate(channel_indices):
            if idx < len(axes2):
                feature_map = pooled_output[0, :, :, channel_idx]
                axes2[idx].imshow(feature_map, cmap='viridis')
                axes2[idx].set_title(f"Channel {channel_idx}")
                axes2[idx].axis('off')
        
        for idx in range(len(channel_indices), len(axes2)):
            axes2[idx].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig2)

with tab2:
    st.markdown("### ⚖️ Max Pooling vs Average Pooling")
    st.markdown("""
    <div class="comparison-container">
    <h4>Key Differences:</h4>
    
    **Max Pooling (🟧):**
    - Takes the <strong>maximum</strong> value from each window
    - Preserves strongest features
    - More commonly used in practice
    - Better for edge/feature detection
    
    **Average Pooling (🟡):**
    - Takes the <strong>average</strong> value from each window
    - Provides smoother downsampling
    - Reduces noise sensitivity
    - Sometimes used in final layers
    </div>
    """, unsafe_allow_html=True)
    
    # Create both models for comparison
    max_model = create_model("Max Pooling", pool_size, stride)
    avg_model = create_model("Average Pooling", pool_size, stride)
    
    # Get outputs
    max_output = max_model.predict(img_array)
    avg_output = avg_model.predict(img_array)
    
    # Compare first 4 channels
    st.markdown("#### Side-by-side Comparison (First 4 Channels)")
    
    for channel in range(4):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"##### Max Pooling - Channel {channel}")
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            
            ax[0].imshow(conv_output[0, :, :, channel], cmap='viridis')
            ax[0].set_title("Before Pooling")
            ax[0].axis('off')
            
            ax[1].imshow(max_output[0, :, :, channel], cmap='viridis')
            ax[1].set_title("After Max Pooling")
            ax[1].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            st.markdown(f"##### Average Pooling - Channel {channel}")
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            
            ax[0].imshow(conv_output[0, :, :, channel], cmap='viridis')
            ax[0].set_title("Before Pooling")
            ax[0].axis('off')
            
            ax[1].imshow(avg_output[0, :, :, channel], cmap='viridis')
            ax[1].set_title("After Average Pooling")
            ax[1].axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)

with tab3:
    st.markdown("### 📊 Tensor Shape Analysis")
    
    # Calculate reduction factors
    height_ratio = pooled_output.shape[1] / conv_output.shape[1]
    width_ratio = pooled_output.shape[2] / conv_output.shape[2]
    spatial_reduction = (1 - (pooled_output.shape[1] * pooled_output.shape[2]) / 
                        (conv_output.shape[1] * conv_output.shape[2])) * 100
    
    st.markdown(f"""
    <div class="pooling-card">
    <h4>Shape Transformation:</h4>
    
    **Input to Conv2D:** (128, 128, 3) → 49,152 values
    
    **After Conv2D:** ({conv_output.shape[1]}, {conv_output.shape[2]}, {conv_output.shape[3]}) → 
    {conv_output.shape[1] * conv_output.shape[2] * conv_output.shape[3]:,} values
    
    **After {pooling_type}:** ({pooled_output.shape[1]}, {pooled_output.shape[2]}, {pooled_output.shape[3]}) → 
    {pooled_output.shape[1] * pooled_output.shape[2] * pooled_output.shape[3]:,} values
    
    **Spatial Reduction:** {spatial_reduction:.1f}%
    
    **Height reduction:** {height_ratio:.2f}x
    **Width reduction:** {width_ratio:.2f}x
    </div>
    """, unsafe_allow_html=True)
    
    # Visualize shape changes
    st.markdown("#### 🎯 Pooling Operation Visualization")
    
    # Create a sample 2D array to demonstrate pooling
    sample_size = 8
    sample_array = np.random.rand(sample_size, sample_size)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Sample Window Before Pooling:**")
        st.code(f"""
        Window size: {pool_size}×{pool_size}
        Stride: {stride}
        
        Example values:
        {sample_array[:pool_size, :pool_size]}
        """)
        
        if pooling_type == "Max Pooling":
            result = np.max(sample_array[:pool_size, :pool_size])
            operation = f"max = {result:.3f}"
        else:
            result = np.mean(sample_array[:pool_size, :pool_size])
            operation = f"average = {result:.3f}"
        
        st.markdown(f"**{pooling_type} Result:**")
        st.info(f"{operation}")
    
    with col2:
        st.markdown("**Visual Representation:**")
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        
        # Before pooling
        im1 = ax1.imshow(sample_array, cmap='Oranges')
        ax1.set_title(f"Before Pooling\n{pool_size_str} window")
        plt.colorbar(im1, ax=ax1)
        
        # Highlight pooling window
        for i in range(pool_size):
            for j in range(pool_size):
                ax1.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                          fill=False, edgecolor='red', linewidth=2))
        
        # After pooling (simplified)
        pooled_sample = np.zeros((sample_size // stride, sample_size // stride))
        pooled_sample[0, 0] = result
        
        im2 = ax2.imshow(pooled_sample, cmap='Oranges', vmin=0, vmax=1)
        ax2.set_title(f"After {pooling_type}")
        plt.colorbar(im2, ax=ax2)
        
        plt.tight_layout()
        st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #FF6B35;">
    <strong>🧠 CNN Pooling Layer Visualizer</strong> | 
    Built with Streamlit & TensorFlow | 
    Created for Deep Learning Education
</div>
""", unsafe_allow_html=True)