import base64
import mimetypes
import os

def to_data_url(file_path: str) -> str:
    """
    Convert a file to a data URL string.
    Format: data:<mime_type>;base64,<base64_data>
    """
    mime_type, _ = mimetypes.guess_type(file_path)
    if not mime_type:
        mime_type = "application/octet-stream"
        
    with open(file_path, "rb") as fh:
        encoded_data = base64.b64encode(fh.read()).decode("utf-8")
        
    return f"data:{mime_type};base64,{encoded_data}"
