"""OCR and image processing tools"""
import io
import re
import os
import uuid
import time
import httpx
from typing import Dict, Any
from PIL import Image
import pytesseract


class ImageToJSONTool:
    """Tool for extracting text and structured data from images"""
    
    @staticmethod
    def extract_text_from_image(image_data: bytes) -> str:
        """Extract text from image using OCR"""
        try:
            image = Image.open(io.BytesIO(image_data))
            text = pytesseract.image_to_string(image, lang='eng+ind')
            return text.strip()
        except Exception as e:
            raise Exception(f"OCR processing failed: {str(e)}")

    @staticmethod
    def parse_warehouse_document(text: str) -> Dict[str, Any]:
        """Parse warehouse document text into structured JSON"""
        clean = lambda x: x.replace("  ", " ").strip()
        lines = [clean(l) for l in text.split("\n") if clean(l)]

        data = {
            "document_type": "warehouse_document",
            "raw_text": text,
            "extracted_fields": {}
        }

        extracted = data["extracted_fields"]

        # Invoice Number
        invoice_match = re.search(r'(?:Invoice\s*no[: ]+|INV[: ]+)([A-Z0-9-]+)', text, re.I)
        if invoice_match:
            extracted["invoice_number"] = invoice_match.group(1)

        # Invoice Date
        date_match = re.search(r'(\d{1,2}[/-]\d{1,2}[/-]\d{4})', text)
        if date_match:
            extracted["invoice_date"] = date_match.group(1)

        # Seller & Buyer block detection
        seller_block = []
        buyer_block = []

        capture = None
        for line in lines:
            if "Seller:" in line:
                capture = "seller"
                continue
            if "Client:" in line or "Buyer:" in line:
                capture = "buyer"
                continue

            if capture == "seller":
                seller_block.append(line)
                if len(seller_block) >= 2:
                    capture = None

            if capture == "buyer":
                buyer_block.append(line)
                if len(buyer_block) >= 2:
                    capture = None

        if seller_block:
            extracted["seller_name"] = seller_block[0]
            extracted["seller_address"] = seller_block[1] if len(seller_block) > 1 else None

        if buyer_block:
            extracted["buyer_name"] = buyer_block[0]
            extracted["buyer_address"] = buyer_block[1] if len(buyer_block) > 1 else None

        # Tax ID
        tax = re.findall(r'Tax\s*Id[: ]+([0-9-]+)', text)
        if len(tax) >= 1:
            extracted["seller_tax_id"] = tax[0]
        if len(tax) >= 2:
            extracted["buyer_tax_id"] = tax[1]

        # IBAN
        iban = re.search(r'IBAN[: ]+([A-Z0-9]+)', text)
        if iban:
            extracted["seller_iban"] = iban.group(1)

        # Items parsing
        items = []
        current_desc = ""

        def normalize(x):
            return re.sub(r"[ ,](?=\d{3})", "", x).replace(",", ".")

        item_pattern = r"(\d+[.,]?\d*)\s+each\s+([0-9.,]+)\s+([0-9.,]+)\s+(\d+)%\s+([0-9.,]+)"

        for line in lines:
            m = re.search(item_pattern, line)
            if m:
                quantity = m.group(1)
                unit = m.group(2)
                net = m.group(3)
                vat = m.group(4)
                gross = m.group(5)

                items.append({
                    "description": current_desc.strip() if current_desc else line.split(m.group(0))[0].strip(),
                    "quantity": normalize(quantity),
                    "unit_price": normalize(unit),
                    "net_worth": normalize(net),
                    "vat_percent": vat,
                    "gross_worth": normalize(gross),
                })

                current_desc = ""
            else:
                if any(k in line.lower() for k in ["each", "%", "net"]):
                    continue
                if len(line.split()) < 3:
                    continue
                current_desc += " " + line

        if items:
            extracted["items"] = items

        # Raw lines
        extracted["lines"] = lines[:40]

        return data

    @staticmethod
    async def process_image_bytes(image_data: bytes) -> Dict[str, Any]:
        """Process image bytes and return JSON"""
        text = ImageToJSONTool.extract_text_from_image(image_data)
        json_data = ImageToJSONTool.parse_warehouse_document(text)
        return json_data

    @staticmethod
    async def process_image_url(image_url: str, base_url: str) -> Dict[str, Any]:
        """Process image from URL"""
        print(f"Processing image: {image_url}")
        
        PUBLIC_DIR = os.path.join(os.getcwd(), "public")
        os.makedirs(PUBLIC_DIR, exist_ok=True)
        
        # Handle local files
        if "/public/" in image_url:
            if image_url.startswith(base_url):
                local_path = image_url.replace(base_url, "")
            elif image_url.startswith("http"):
                local_path = "/" + image_url.split("/public/", 1)[1] if "/public/" in image_url else image_url
                local_path = "/public/" + local_path.split("/public/")[-1]
            else:
                local_path = image_url
            
            local_file = os.path.join(os.getcwd(), local_path.lstrip('/'))
            
            if os.path.exists(local_file):
                print(f"Using existing file: {local_path}")
                with open(local_file, 'rb') as f:
                    image_data = f.read()
                
                result = await ImageToJSONTool.process_image_bytes(image_data)
                
                filename_base = os.path.basename(local_file).rsplit('.', 1)[0]
                result["image_url"] = f"{base_url}{local_path}"
                
                pdf_path = local_path.rsplit('.', 1)[0] + '.pdf'
                pdf_file = os.path.join(os.getcwd(), pdf_path.lstrip('/'))
                
                if os.path.exists(pdf_file):
                    result["file_download"] = f"{base_url}{pdf_path}"
                else:
                    try:
                        img = Image.open(io.BytesIO(image_data)).convert('RGB')
                        img.save(pdf_file, "PDF")
                        result["file_download"] = f"{base_url}{pdf_path}"
                    except Exception as e:
                        print(f"PDF creation failed: {e}")
                        result["file_download_error"] = str(e)
                
                return result
        
        # Download remote image
        print(f"Downloading remote image...")
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(image_url)
            response.raise_for_status()
            image_data = response.content
        
        result = await ImageToJSONTool.process_image_bytes(image_data)
        
        # Save files
        try:
            img = Image.open(io.BytesIO(image_data)).convert('RGB')
            base_name = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
            
            # Save image
            img_filename = f"{base_name}.png"
            img_path = os.path.join(PUBLIC_DIR, img_filename)
            img.save(img_path, "PNG")
            result["image_url"] = f"{base_url}/public/{img_filename}"
            
            # Save PDF
            pdf_filename = f"{base_name}.pdf"
            pdf_path = os.path.join(PUBLIC_DIR, pdf_filename)
            img.save(pdf_path, "PDF")
            result["file_download"] = f"{base_url}/public/{pdf_filename}"
            
            print(f"Files saved: {img_filename}, {pdf_filename}")
            
        except Exception as e:
            print(f"File save failed: {e}")
            result["file_download_error"] = str(e)
        
        return result
