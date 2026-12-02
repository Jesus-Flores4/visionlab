import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title='VisionLab | OpenCV Studio', page_icon='🔬', layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1250px}h1{letter-spacing:-.04em}div[data-testid="stMetric"]{background:#172238;border-radius:12px;padding:12px}</style>''', unsafe_allow_html=True)
st.title('🔬 VisionLab')
st.caption('Interactive computer vision studio · OpenCV + Streamlit')

file = st.file_uploader('Upload a JPG or PNG image', type=['jpg','jpeg','png'])
if file is None:
    st.info('Upload an image to start. Four tools are available: Enhance, Clean, Remove Background, and Annotate.')
    st.stop()
try:
    pil = ImageOps.exif_transpose(Image.open(file)).convert('RGB')
    if pil.width * pil.height > 18_000_000:
        st.error('Image is too large. Please upload an image smaller than 18 megapixels.')
        st.stop()
    rgb = np.array(pil)
except Exception as exc:
    st.error(f'Unable to read this image: {exc}')
    st.stop()

h, w = rgb.shape[:2]
mode = st.sidebar.radio('Choose a tool', ['Image Enhancer','Document Cleaner','Background Remover','Image Annotator'])
st.sidebar.caption(f'Input: {w} × {h} pixels')
result = rgb.copy()
export_rgba = False

if mode == 'Image Enhancer':
    st.subheader('Image Enhancer')
    brightness = st.sidebar.slider('Brightness', -100, 100, 0)
    contrast = st.sidebar.slider('Contrast multiplier', 0.5, 3.0, 1.0, 0.05)
    clip = st.sidebar.checkbox('Prevent uint8 overflow (clip)', value=True)
    # OpenCV addition/subtraction is saturating, so work in signed space for the optional wrap demonstration.
    base = rgb.astype(np.float64)
    adjusted = cv2.multiply(base, np.ones_like(base, dtype=np.float64), scale=contrast)
    if brightness >= 0:
        adjusted = cv2.add(adjusted, np.full_like(adjusted, float(brightness)))
    else:
        adjusted = cv2.subtract(adjusted, np.full_like(adjusted, float(-brightness)))
    if clip:
        result = np.clip(adjusted, 0, 255).astype(np.uint8)
    else:
        result = np.mod(np.floor(adjusted), 256).astype(np.uint8)  # Intentional wraparound for classroom demonstration.
    st.caption('Uncheck clipping to demonstrate what happens when out-of-range values are converted to uint8.')

elif mode == 'Document Cleaner':
    st.subheader('Document Cleaner')
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    method = st.sidebar.selectbox('Threshold method', ['Global','Global inverse','Adaptive mean','Adaptive Gaussian','Otsu','Otsu inverse'])
    threshold = st.sidebar.slider('Global threshold', 0, 255, 130, disabled=method not in ('Global','Global inverse'))
    block = st.sidebar.slider('Adaptive neighborhood size (odd)', 3, 101, 25, 2, disabled=not method.startswith('Adaptive'))
    c = st.sidebar.slider('Adaptive C', -20, 30, 10, disabled=not method.startswith('Adaptive'))
    if method == 'Global':
        _, processed = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    elif method == 'Global inverse':
        _, processed = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    elif method == 'Adaptive mean':
        processed = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,block,c)
    elif method == 'Adaptive Gaussian':
        processed = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,block,c)
    elif method == 'Otsu':
        otsu, processed = cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        st.caption(f'Otsu automatically selected threshold: {otsu:.0f}')
    else:
        otsu, processed = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
        st.caption(f'Otsu automatically selected threshold: {otsu:.0f}')
    result = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)

elif mode == 'Background Remover':
    st.subheader('Background Remover')
    st.caption('Threshold-based masking works best with a light or dark, relatively uniform background; it is not semantic AI segmentation.')
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    threshold = st.sidebar.slider('Mask threshold', 0, 255, 170)
    foreground = st.sidebar.radio('Keep foreground', ['Dark pixels','Light pixels'])
    soften = st.sidebar.slider('Edge feathering', 0, 21, 0)
    flag = cv2.THRESH_BINARY_INV if foreground == 'Dark pixels' else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray,threshold,255,flag)
    if soften > 0:
        k = soften if soften % 2 else soften + 1
        mask = cv2.GaussianBlur(mask,(k,k),0)
    rgba = cv2.merge([rgb[:,:,0],rgb[:,:,1],rgb[:,:,2],mask])
    result = rgba
    export_rgba = True

else:
    st.subheader('Image Annotator')
    shape = st.sidebar.selectbox('Annotation shape', ['Rectangle','Circle','Line'])
    x1 = st.sidebar.slider('Start X (%)',0,100,20)
    y1 = st.sidebar.slider('Start Y (%)',0,100,20)
    x2 = st.sidebar.slider('End X (%)',0,100,80)
    y2 = st.sidebar.slider('End Y (%)',0,100,80)
    label = st.sidebar.text_input('Caption', 'Highlighted region', max_chars=90)
    color_hex = st.sidebar.color_picker('Annotation color','#00FFFF')
    thickness = st.sidebar.slider('Line thickness',1,15,3)
    color = tuple(int(color_hex[i:i+2],16) for i in (1,3,5))
    p1 = (min(w-1,round(x1*(w-1)/100)),min(h-1,round(y1*(h-1)/100)))
    p2 = (min(w-1,round(x2*(w-1)/100)),min(h-1,round(y2*(h-1)/100)))
    if shape == 'Rectangle':
        cv2.rectangle(result,p1,p2,color,thickness)
    elif shape == 'Circle':
        radius = max(1,round(np.hypot(p2[0]-p1[0],p2[1]-p1[1])))
        cv2.circle(result,p1,radius,color,thickness)
    else:
        cv2.line(result,p1,p2,color,thickness)
    if label:
        scale = max(0.45,min(w/900,1.5))
        text_y = max(20,p1[1]-10)
        cv2.putText(result,label,(p1[0],text_y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,max(1,thickness//2),cv2.LINE_AA)

left,right = st.columns(2)
with left:
    st.markdown('**Original**')
    st.image(rgb, use_container_width=True)
with right:
    st.markdown('**Processed**')
    if export_rgba:
        # Checkerboard preview so transparent areas remain visible in Streamlit.
        tile = 16
        yy,xx = np.indices((h,w))
        checker = np.where(((xx//tile+yy//tile)%2)[...,None]==0,220,180).astype(np.uint8)
        checker = np.repeat(checker,3,axis=2)
        alpha = result[:,:,3:4].astype(np.float32)/255.0
        preview = np.clip(result[:,:,:3]*alpha + checker*(1-alpha),0,255).astype(np.uint8)
        st.image(preview,use_container_width=True)
    else:
        st.image(result,use_container_width=True)

buffer = io.BytesIO()
Image.fromarray(result, mode='RGBA' if export_rgba else 'RGB').save(buffer,format='PNG')
st.download_button('⬇️ Download processed PNG',data=buffer.getvalue(),file_name='visionlab_processed.png',mime='image/png',type='primary')
st.divider()
st.caption('Concepts: OpenCV drawing and annotation · arithmetic and clipping · global/adaptive/Otsu thresholding · masks and alpha channels')
