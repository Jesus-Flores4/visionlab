# VisionLab — Interactive OpenCV Studio

A Streamlit web application for a computer vision class assignment. Upload a JPG/PNG image and compare original and processed results live.

## Four tools
- **Image Enhancer:** brightness using `cv2.add` / `cv2.subtract`, contrast using `cv2.multiply`, and optional clipping vs uint8 overflow.
- **Document Cleaner:** global, inverse, adaptive mean/Gaussian, and Otsu thresholding.
- **Background Remover:** grayscale threshold mask merged as an alpha channel into a downloadable transparent PNG.
- **Image Annotator:** adjustable rectangle, circle, line, color, and caption with OpenCV.

## Run locally
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Deploy publicly (Streamlit Community Cloud)
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, `.streamlit/config.toml`, and `README.md`.
2. Open https://share.streamlit.io/ and select **Create app** from the repository.
3. Choose the `main` branch and `app.py` entrypoint, then deploy.
4. Open the generated public URL in a private browser window to confirm it works without signing in.
5. Submit that URL along with your completed notebook.

## Notes
- Uploaded files are processed in memory, not written to disk.
- Threshold-based background removal is best on simple backgrounds; it is not a semantic segmentation model.
- The no-clipping mode intentionally illustrates integer wraparound; it is not recommended for normal photo enhancement.
