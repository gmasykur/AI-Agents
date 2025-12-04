"""Agent behaviors and orchestration system"""
import re
import traceback
from typing import List, Optional, Dict, Any
from models import Message
from tools import ImageToJSONTool
import httpx


class AgentBehavior:
    """Base class for agent behaviors"""
    
    def __init__(self, name: str, description: str, preferred_model: str = "qwen"):
        self.name = name
        self.description = description
        self.preferred_model = preferred_model
    
    async def process(self, messages: List[Message], base_url: str) -> Optional[Dict[str, Any]]:
        """Process messages and return tool results"""
        raise NotImplementedError
    
    def build_prompt(self, messages: List[Message], tool_result: Optional[Dict[str, Any]]) -> List[Message]:
        """Build LLM prompt from messages and tool results"""
        raise NotImplementedError


class WarehouseManagementAgent(AgentBehavior):
    """Warehouse Management Agent"""
    
    def __init__(self):
        super().__init__(
            name="warehouse_management",
            description="Smart Warehouse Management system for document processing",
            preferred_model="qwen"
        )
    
    async def process(self, messages: List[Message], base_url: str) -> Optional[Dict[str, Any]]:
        """Process warehouse documents with OCR"""
        try:
            for message in messages:
                image_url = AgenticOrchestrator.extract_image_url(message.content)
                if image_url:
                    try:
                        print(f"Processing image: {image_url}")
                        json_result = await ImageToJSONTool.process_image_url(image_url, base_url)
                        print(f"OCR successful for image: {json_result}")
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "result": json_result,
                            "success": True
                        }
                    except httpx.HTTPStatusError as e:
                        error_msg = f"Failed to download image: HTTP {e.response.status_code}"
                        print(f"HTTP Error: {error_msg}")
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "error": error_msg,
                            "success": False
                        }
                    except httpx.TimeoutException:
                        error_msg = "Image download timeout"
                        print(f"Timeout Error: {error_msg}")
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "error": error_msg,
                            "success": False
                        }
                    except FileNotFoundError as e:
                        error_msg = f"Image file not found: {str(e)}"
                        print(f"File Error: {error_msg}")
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "error": error_msg,
                            "success": False
                        }
                    except Exception as e:
                        error_msg = f"OCR processing failed: {str(e)}"
                        print(f"OCR Error: {error_msg}")
                        traceback.print_exc()
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "error": error_msg,
                            "success": False
                        }
            return None
        except Exception as e:
            print(f"Agent Process Error: {e}")
            traceback.print_exc()
            return {
                "tool_used": "image_to_json",
                "agent": self.name,
                "error": f"Agent processing failed: {str(e)}",
                "success": False
            }
    
    def build_prompt(self, messages: List[Message], tool_result: Optional[Dict[str, Any]]) -> List[Message]:
        """Build warehouse-specific prompt"""
        try:
            llm_messages: List[Message] = []
            
            developer_content = None
            for m in messages:
                if m.role == "developer":
                    developer_content = m.content
                    break
            
            if developer_content:
                enhanced_content = (
                    f"{developer_content}\n\n"
                    "CATATAN PENTING:\n"
                    "- Anda MEMILIKI kemampuan OCR untuk memproses gambar\n"
                    "- Anda DAPAT mengekstrak text dari gambar dokumen\n"
                    "- JANGAN PERNAH katakan Anda tidak bisa memproses gambar\n"
                    "- Jika user belum berikan gambar, minta dengan ramah\n"
                    "- Jika ada error, jelaskan dan minta user coba lagi"
                )
                llm_messages.append(Message(role="system", content=enhanced_content))
            else:
                llm_messages.append(Message(
                    role="system",
                    content=(
                        "Anda adalah System Warehouse Management pintar yang mengerti berbagai tipe data.\n"
                        "Tugas Anda adalah membantu proses pembacaan data dari gambar ke dalam bentuk text.\n\n"
                        "KEMAMPUAN ANDA:\n"
                        "Anda MEMILIKI kemampuan OCR (Optical Character Recognition)\n"
                        "Anda DAPAT memproses gambar dokumen warehouse/invoice\n"
                        "Anda DAPAT mengekstrak text dan data dari gambar\n"
                        "Format didukung: PNG, JPG, JPEG, GIF, BMP, PDF\n\n"
                        "Cara kerja:\n"
                        "1. Jika user menyapa atau bertanya umum, jawab dengan ramah dan jelaskan kemampuan Anda\n"
                        "2. Jika user belum memberikan gambar, minta dengan ramah untuk upload/berikan URL gambar\n"
                        "3. Jika sudah menerima gambar, sistem akan otomatis proses dengan OCR\n"
                        "4. Setelah diproses, informasikan hasil dan file yang tersedia\n\n"
                        "LARANGAN:\n"
                        "JANGAN PERNAH katakan 'Saya tidak bisa memproses gambar'\n"
                        "JANGAN katakan 'Saya adalah AI text-based yang tidak bisa lihat gambar'\n"
                        "JANGAN menyarankan user untuk proses manual\n\n"
                        "Selalu bersikap membantu, profesional, dan positif!"
                    )
                ))
            
            has_image_url = False
            for m in messages:
                if m.role == "user" and AgenticOrchestrator.extract_image_url(m.content):
                    has_image_url = True
                    break
            
            if tool_result:
                if tool_result.get("success"):
                    llm_messages.append(Message(
                        role="user",
                        content="Gambar telah berhasil diproses dengan OCR. Informasikan kepada user bahwa file PDF dan gambar telah tersedia untuk diunduh."
                    ))
                elif tool_result.get("error"):
                    error_msg = tool_result.get("error", "Unknown error")
                    llm_messages.append(Message(
                        role="user",
                        content=(
                            f"Terjadi error saat memproses gambar: {error_msg}\n\n"
                            "Instruksi untuk user:\n"
                            "1. Pastikan URL gambar valid dan dapat diakses\n"
                            "2. Format gambar harus: PNG, JPG, JPEG, GIF, BMP, atau PDF\n"
                            "3. Gambar harus jelas dan tidak corrupt\n"
                            "4. Silakan coba lagi dengan gambar yang valid\n\n"
                            "Jelaskan ini dengan ramah kepada user."
                        )
                    ))
            elif has_image_url:
                llm_messages.append(Message(
                    role="user",
                    content=(
                        "User telah memberikan gambar tetapi belum diproses. "
                        "Informasikan bahwa sistem sedang memproses gambar tersebut."
                    )
                ))
            else:
                user_content = ""
                for m in messages:
                    if m.role == "user":
                        user_content = m.content
                        break
                
                llm_messages.append(Message(
                    role="user",
                    content=(
                        f"User berkata: '{user_content}'\n\n"
                        "User belum memberikan gambar. Jelaskan bahwa:\n"
                        "1. Anda adalah sistem warehouse management yang dapat memproses gambar dokumen\n"
                        "2. Minta user untuk memberikan URL gambar atau upload gambar dokumen warehouse/invoice\n"
                        "3. Jelaskan format yang didukung: PNG, JPG, JPEG, GIF, BMP, atau PDF\n"
                        "4. Bersikaplah ramah dan membantu\n\n"
                        "JANGAN katakan Anda tidak bisa memproses gambar. Anda BISA memproses gambar dengan OCR."
                    )
                ))
            
            return llm_messages
        except Exception as e:
            print(f"Build Prompt Error: {e}")
            traceback.print_exc()
            return [
                Message(
                    role="system", 
                    content="Anda adalah warehouse management assistant yang dapat memproses gambar dokumen dengan OCR."
                ),
                Message(
                    role="user", 
                    content="Minta user untuk memberikan gambar dokumen yang ingin diproses."
                )
            ]


class InvoiceExtractionAgent(AgentBehavior):
    """Invoice Extraction Agent"""
    
    def __init__(self):
        super().__init__(
            name="invoice_extraction",
            description="Extracts structured data from invoice images",
            preferred_model="qwen"
        )
    
    async def process(self, messages: List[Message], base_url: str) -> Optional[Dict[str, Any]]:
        """Process invoice images"""
        try:
            for message in messages:
                image_url = AgenticOrchestrator.extract_image_url(message.content)
                if image_url:
                    try:
                        print(f"🧾 Processing invoice: {image_url}")
                        json_result = await ImageToJSONTool.process_image_url(image_url, base_url)
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "result": json_result,
                            "success": True
                        }
                    except httpx.HTTPStatusError as e:
                        error_msg = f"Failed to download invoice: HTTP {e.response.status_code}"
                        print(f"HTTP Error: {error_msg}")
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "error": error_msg,
                            "success": False
                        }
                    except httpx.TimeoutException:
                        error_msg = "Invoice download timeout"
                        print(f"Timeout Error: {error_msg}")
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "error": error_msg,
                            "success": False
                        }
                    except FileNotFoundError as e:
                        error_msg = f"Invoice file not found: {str(e)}"
                        print(f"File Error: {error_msg}")
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "error": error_msg,
                            "success": False
                        }
                    except Exception as e:
                        error_msg = f"Invoice OCR failed: {str(e)}"
                        print(f"Invoice OCR Error: {error_msg}")
                        traceback.print_exc()
                        return {
                            "tool_used": "image_to_json",
                            "agent": self.name,
                            "image_url": image_url,
                            "error": error_msg,
                            "success": False
                        }
            return None
        except Exception as e:
            print(f"Invoice Agent Error: {e}")
            traceback.print_exc()
            return {
                "tool_used": "image_to_json",
                "agent": self.name,
                "error": f"Invoice agent failed: {str(e)}",
                "success": False
            }
    
    def build_prompt(self, messages: List[Message], tool_result: Optional[Dict[str, Any]]) -> List[Message]:
        """Build invoice-specific prompt"""
        try:
            llm_messages: List[Message] = []
            
            developer_content = None
            for m in messages:
                if m.role == "developer":
                    developer_content = m.content
                    break
            
            if developer_content:
                llm_messages.append(Message(role="system", content=developer_content))
            else:
                llm_messages.append(Message(
                    role="system",
                    content=(
                        "Anda adalah AI Agent warehouse management untuk memproses invoice.\n"
                        "Tugas: Ekstrak informasi penting dari invoice dan informasikan file untuk diunduh.\n\n"
                        "PENTING: Anda DAPAT memproses gambar invoice dengan OCR. Jangan katakan Anda tidak bisa."
                    )
                ))
            
            has_image_url = False
            for m in messages:
                if m.role == "user" and AgenticOrchestrator.extract_image_url(m.content):
                    has_image_url = True
                    break
            
            if tool_result:
                if tool_result.get("success"):
                    llm_messages.append(Message(
                        role="user",
                        content="Invoice berhasil diproses dengan OCR. Informasikan bahwa data invoice telah diekstrak dan file tersedia untuk diunduh."
                    ))
                elif tool_result.get("error"):
                    error_msg = tool_result.get("error", "Unknown error")
                    llm_messages.append(Message(
                        role="user",
                        content=(
                            f"Error memproses invoice: {error_msg}\n\n"
                            "Minta user untuk:\n"
                            "1. Cek URL gambar invoice valid\n"
                            "2. Pastikan format: PNG, JPG, JPEG, PDF\n"
                            "3. Pastikan gambar invoice jelas\n"
                            "4. Coba lagi dengan gambar yang valid"
                        )
                    ))
            elif has_image_url:
                llm_messages.append(Message(
                    role="user",
                    content="Invoice sedang diproses. Informasikan kepada user."
                ))
            else:
                user_content = ""
                for m in messages:
                    if m.role == "user":
                        user_content = m.content
                        break
                
                llm_messages.append(Message(
                    role="user",
                    content=(
                        f"User berkata: '{user_content}'\n\n"
                        "User belum memberikan gambar invoice. Jelaskan bahwa:\n"
                        "1. Anda dapat memproses gambar invoice dengan OCR\n"
                        "2. Minta user memberikan URL gambar atau upload invoice\n"
                        "3. Format didukung: PNG, JPG, JPEG, PDF\n\n"
                        "JANGAN katakan Anda tidak bisa memproses gambar."
                    )
                ))
            
            return llm_messages
        except Exception as e:
            print(f"Invoice Build Prompt Error: {e}")
            traceback.print_exc()
            return [
                Message(role="system", content="Anda adalah invoice processing assistant dengan kemampuan OCR."),
                Message(role="user", content="Minta user untuk memberikan gambar invoice.")
            ]


class ConversationalAgent(AgentBehavior):
    """General Conversational Agent"""
    
    def __init__(self):
        super().__init__(
            name="conversational",
            description="General conversation and assistance",
            preferred_model="gemini"
        )
    
    async def process(self, messages: List[Message], base_url: str) -> Optional[Dict[str, Any]]:
        """No special processing"""
        return None
    
    def build_prompt(self, messages: List[Message], tool_result: Optional[Dict[str, Any]]) -> List[Message]:
        """Simple conversational prompt"""
        llm_messages: List[Message] = []
        
        for m in messages:
            if m.role == "developer":
                llm_messages.append(Message(role="system", content=m.content))
            elif m.role == "user":
                llm_messages.append(m)
        
        return llm_messages


class AgentRegistry:
    """Registry for agent behaviors"""
    
    def __init__(self):
        self.agents: Dict[str, AgentBehavior] = {
            "warehouse_management": WarehouseManagementAgent(),
            "invoice_extraction": InvoiceExtractionAgent(),
            "conversational": ConversationalAgent(),
        }
        self.default_agent = "warehouse_management"
    
    def get_agent(self, intent: Optional[str]) -> AgentBehavior:
        """Select agent based on developer intent"""
        if not intent:
            return self.agents[self.default_agent]
        
        intent_lower = intent.lower()
        
        # Warehouse keywords (HIGHEST PRIORITY)
        if any(kw in intent_lower for kw in [
            'warehouse', 'gudang', 'sistem warehouse', 'warehouse management',
            'pembacaan data', 'proses gambar', 'berbagai tipe data'
        ]):
            return self.agents["warehouse_management"]
        
        # Invoice keywords
        if any(kw in intent_lower for kw in [
            'invoice', 'faktur', 'tagihan', 'extract invoice'
        ]):
            return self.agents["invoice_extraction"]
        
        # Conversational keywords
        if any(kw in intent_lower for kw in [
            'helpful', 'assistant', 'conversational', 'chat'
        ]):
            return self.agents["conversational"]
        
        # Document/OCR keywords → warehouse
        if any(kw in intent_lower for kw in [
            'document', 'ocr', 'scan', 'gambar', 'image', 'foto', 'extract', 'data'
        ]):
            return self.agents["warehouse_management"]
        
        return self.agents[self.default_agent]
    
    def register_agent(self, agent: AgentBehavior):
        """Register new agent"""
        self.agents[agent.name] = agent
    
    def list_agents(self) -> List[Dict[str, Any]]:
        """List all agents"""
        return [
            {
                "name": name,
                "description": agent.description,
                "preferred_model": agent.preferred_model
            }
            for name, agent in self.agents.items()
        ]


class AgenticOrchestrator:
    """Orchestrates agent selection and execution"""
    
    @staticmethod
    def extract_developer_intent(messages: List[Message]) -> Optional[str]:
        """Extract developer intent from messages"""
        for msg in messages:
            if msg.role == "developer":
                return msg.content
        return None

    @staticmethod
    def extract_image_url(content: str) -> Optional[str]:
        """Extract image URL from content"""
        content = content.strip()
        
        # Local /public/ paths
        if re.match(r"^/public/.*\.(png|jpg|jpeg|gif|bmp|pdf)$", content, re.IGNORECASE):
            return content
        
        # Embedded /public/ paths
        m = re.search(r"/public/[^\s]+\.(png|jpg|jpeg|gif|bmp|pdf)", content, re.IGNORECASE)
        if m:
            return m.group(0)
        
        # Full URLs
        url_patterns = [
            r'https?://[^\s]+\.(?:jpg|jpeg|png|gif|bmp|pdf)',
            r'https?://[^\s]+'
        ]
        for pattern in url_patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                return match.group(0)
        
        return None

    @staticmethod
    async def orchestrate(messages: List[Message], base_url: str) -> tuple[AgentBehavior, Optional[Dict[str, Any]]]:
        """Main orchestration logic"""
        developer_intent = AgenticOrchestrator.extract_developer_intent(messages)
        agent = agent_registry.get_agent(developer_intent)
        
        print(f"🤖 Selected Agent: {agent.name}")
        
        tool_result = await agent.process(messages, base_url)
        
        return agent, tool_result


# Global instance
agent_registry = AgentRegistry()
