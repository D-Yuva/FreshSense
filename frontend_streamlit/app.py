import streamlit as st
import requests
from io import BytesIO
from PIL import Image

# Configuration
API_URL = "http://127.0.0.1:5001"

st.set_page_config(page_title="FreshSense AI", page_icon="🍎")

st.title("🍎 FreshSense: Food Freshness Detection")
st.markdown("""
Upload an image of a fruit to detect its freshness level using AI. 
This system uses **MobileNetV2** for classification and **Grad-CAM** for explainable AI.
""")

st.sidebar.header("Instructions")
st.sidebar.info("""
1. Upload a clear image of a fruit.
2. The AI will classify it as Fresh, Medium, or Rotten.
3. A heatmap will show which parts of the fruit influenced the decision.
""")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    if st.button('Analyze Freshness'):
        with st.spinner('Analyzing...'):
            try:
                # Prepare the image for the API request
                img_bytes = BytesIO()
                # Ensure image is in RGB mode for JPEG saving
                rgb_image = image.convert('RGB')
                rgb_image.save(img_bytes, format='JPEG')
                files = {'image': ('image.jpg', img_bytes.getvalue(), 'image/jpeg')}
                
                # Make the request to the Flask backend
                response = requests.post(f"{API_URL}/predict", files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    
                    st.divider()
                    
                    # Layout for results
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Results")
                        st.metric("Freshness Score", f"{result['score']}%")
                        st.write(f"**Classification:** {result['class']}")
                        st.write(f"**Explanation:** {result['explanation']}")
                    
                    with col2:
                        st.subheader("Defect Heatmap (Grad-CAM)")
                        # Display the heatmap from the backend
                        st.image(f"{API_URL}{result['heatmap_url']}", use_column_width=True)
                        st.caption("Heatmap shows areas of interest detected by the AI.")
                        
                else:
                    st.error(f"Error from server: {response.status_code}")
            except Exception as e:
                st.error(f"Connection failed: {e}")
                st.info("Make sure the Flask backend is running on port 5001.")

st.divider()
st.caption("Powered by TensorFlow & Streamlit")
