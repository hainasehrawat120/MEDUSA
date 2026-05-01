try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False
from PIL import Image, ImageEnhance

class OCREngine:
    """Wrapper for PyTesseract to extract text from screenshots."""
    
    def __init__(self, tesseract_cmd=None):
        if tesseract_cmd and PYTESSERACT_AVAILABLE:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
            
    def _preprocess(self, image: Image.Image) -> Image.Image:
        """Apply filters to improve OCR accuracy on screen text."""
        # Convert to grayscale
        gray = image.convert('L')
        # Increase contrast
        enhancer = ImageEnhance.Contrast(gray)
        contrast_img = enhancer.enhance(2.0)
        # Simple binarization (thresholding)
        return contrast_img.point(lambda p: 255 if p > 128 else 0)

    def extract_text(self, image: Image.Image) -> str:
        """Extract text from a PIL Image."""
        if not PYTESSERACT_AVAILABLE:
            return "[OCR Error: pytesseract not installed]"
        try:
            processed = self._preprocess(image)
            text = pytesseract.image_to_string(processed, lang='eng')
            return text.strip()
        except Exception as e:
            from medusa.core.alert_manager import AlertManager
            # Could not connect to tesseract or path missing
            return f"[OCR Error: {str(e)}]"
