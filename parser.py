import requests
from bs4 import BeautifulSoup
import pandas as pd
from urllib.parse import urljoin
import time
import os
import re
import PyPDF2
import ssl
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Отключаем проверку SSL для .gov.by сайтов
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

class BelarusTelecomParser:
    def __init__(self, base_url="https://beltelecom.by"):
        self.base_url = base_url
        self.session = requests.Session()
        
        # Настраиваем повторные попытки
        retry_strategy = Retry(
            total=3,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8'
        })
        
        # Игнорируем SSL ошибки для .gov.by
        self.session.verify = False
    
    def download_document(self, doc_info, save_dir="documents/"):
        """Улучшенное скачивание с обработкой ошибок"""
        os.makedirs(save_dir, exist_ok=True)
        
        try:
            print(f"⬇️ Скачиваем: {doc_info['title']}")
            
            # Для .gov.by сайтов отключаем проверку SSL
            verify_ssl = not any(domain in doc_info['url'] for domain in ['.gov.by', 'gosstandart.by'])
            
            response = self.session.get(doc_info['url'], stream=True, timeout=30, verify=verify_ssl)
            
            if response.status_code != 200:
                print(f"❌ Ошибка HTTP {response.status_code} для {doc_info['url']}")
                return None
            
            # Определяем правильное расширение файла
            filename = self.get_correct_filename(doc_info, response)
            filepath = os.path.join(save_dir, filename)
            
            # Сохраняем файл
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            
            # Проверяем размер файла
            file_size = os.path.getsize(filepath)
            if file_size == 0:
                print(f"❌ Файл пустой: {filename}")
                os.remove(filepath)
                return None
            
            print(f"✅ Файл сохранен: {filename} ({file_size} bytes)")
            
            # Извлекаем текст
            text = self.extract_text_from_file(filepath)
            
            doc_info['local_path'] = filepath
            doc_info['content'] = text
            doc_info['content_length'] = len(text)
            doc_info['download_success'] = True
            doc_info['file_size'] = file_size
            
            return doc_info
            
        except Exception as e:
            print(f"❌ Ошибка при скачивании {doc_info['url']}: {e}")
            doc_info['download_success'] = False
            doc_info['error'] = str(e)
            return doc_info
    
    def get_correct_filename(self, doc_info, response):
        """Определяем правильное имя файла и расширение"""
        filename = doc_info['filename']
        
        # Если нет расширения, определяем по Content-Type
        if '.' not in filename:
            content_type = response.headers.get('content-type', '').lower()
            if 'pdf' in content_type:
                filename += '.pdf'
            elif 'msword' in content_type or 'word' in content_type:
                filename += '.doc'
            elif 'document' in content_type:
                filename += '.docx'
            else:
                filename += '.bin'
        
        # Исправляем расширения .DOC которые на самом деле .DOCX и наоборот
        if filename.lower().endswith('.docx') and 'msword' in response.headers.get('content-type', '').lower():
            filename = filename[:-5] + '.doc'
        elif filename.lower().endswith('.doc') and 'openxml' in response.headers.get('content-type', '').lower():
            filename = filename[:-4] + '.docx'
        
        return filename
    
    def extract_text_from_file(self, filepath):
        """Улучшенное извлечение текста с обработкой разных форматов"""
        if not os.path.exists(filepath):
            return "[Файл не существует]"
        
        ext = filepath.lower().split('.')[-1]
        
        try:
            if ext == 'pdf':
                return self.extract_text_from_pdf(filepath)
            elif ext == 'docx':
                return self.extract_text_from_docx(filepath)
            elif ext == 'doc':
                return self.extract_text_from_old_doc(filepath)
            elif ext in ['txt', 'html', 'htm']:
                return self.extract_text_from_text(filepath)
            else:
                return f"[Формат .{ext} не поддерживается]"
                
        except Exception as e:
            return f"[Ошибка извлечения текста: {str(e)}]"
    
    def extract_text_from_pdf(self, pdf_path):
        """Извлечение текста из PDF"""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text if text.strip() else "[PDF не содержит текста или защищен]"
        except Exception as e:
            return f"[Ошибка чтения PDF: {str(e)}]"
    
    def extract_text_from_docx(self, docx_path):
        """Извлечение текста из DOCX"""
        if not DOCX_AVAILABLE:
            return "[Установите python-docx: pip install python-docx]"
        
        try:
            doc = Document(docx_path)
            text = ""
            for paragraph in doc.paragraphs:
                if paragraph.text:
                    text += paragraph.text + "\n"
            return text if text.strip() else "[DOCX не содержит текста]"
        except Exception as e:
            return f"[Ошибка чтения DOCX: {str(e)}]"
    
    def extract_text_from_old_doc(self, doc_path):
        """Извлечение текста из старых .DOC файлов"""
        try:
            # Пытаемся использовать antiword если установлен
            try:
                import subprocess
                result = subprocess.run(['antiword', doc_path], capture_output=True, text=True)
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout
            except:
                pass
            
            # Пытаемся использовать catdoc
            try:
                import subprocess
                result = subprocess.run(['catdoc', doc_path], capture_output=True, text=True)
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout
            except:
                pass
       
            try:
                import win32com.client
                word = win32com.client.Dispatch("Word.Application")
                word.Visible = False
                doc = word.Documents.Open(os.path.abspath(doc_path))
                text = doc.Content.Text
                doc.Close()
                word.Quit()
                return text
            except:
                pass
            
            return "[Для чтения .DOC файлов установите antiword (Linux/Mac) или используйте Windows с MS Word]"
            
        except Exception as e:
            return f"[Ошибка чтения DOC: {str(e)}]"
    
    def extract_text_from_text(self, filepath):
        """Извлечение текста из текстовых файлов"""
        encodings = ['utf-8', 'cp1251', 'iso-8859-1', 'windows-1251']
        
        for encoding in encodings:
            try:
                with open(filepath, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
            except Exception as e:
                return f"[Ошибка чтения файла: {str(e)}]"
        
        return "[Не удалось декодировать файл]"
    
    def process_downloaded_documents(self, documents):
        """Обработка уже скачанных документов"""
        processed_docs = []
        
        for doc_info in documents:
            if os.path.exists(doc_info.get('local_path', '')):
                print(f"🔍 Обрабатываем существующий файл: {doc_info['title']}")
                
                # Извлекаем текст из файла
                text = self.extract_text_from_file(doc_info['local_path'])
                
                doc_info['content'] = text
                doc_info['content_length'] = len(text)
                doc_info['processed'] = True
                
                processed_docs.append(doc_info)
                
                print(f"✅ Обработан: {doc_info['title']} ({len(text)} символов)")
            else:
                print(f"❌ Файл не найден: {doc_info.get('local_path', 'Unknown')}")
        
        return processed_docs

# Улучшенная функция создания базы знаний
def create_knowledge_base(documents):
    """Создание базы знаний с улучшенной обработкой"""
    knowledge_base = []
    
    if not documents:
        print("⚠️ Документы не найдены, создаем тестовую базу знаний...")
        # Создаем тестовые данные для демонстрации
        test_documents = [
            {
                'title': 'Тестовый документ - Правила оказания услуг связи',
                'url': 'https://beltelecom.by/test',
                'content': '''
                Правила оказания телекоммуникационных услуг РУП "Белтелеком"
                Статья 1. Общие положения. Услуги связи оказываются абонентам на основании договора.
                Статья 2. Порядок подключения. Для подключения необходимо подать заявление.
                Статья 3. Тарифы. Тарифы устанавливаются в соответствии с прейскурантом.
                Статья 4. Технические требования. Оборудование должно соответствовать стандартам.
                ''',
                'file_type': 'PDF'
            }
        ]
        documents = test_documents
    
    successful_docs = [doc for doc in documents if doc.get('content') and len(doc.get('content', '')) > 100]
    print(f"📊 Успешно обработано документов: {len(successful_docs)}/{len(documents)}")
    
    for doc in successful_docs:
        content = doc.get('content', '')
        if len(content) < 50:  # Слишком короткий контент
            continue
            
        metadata = extract_metadata(content)
        chunks = split_into_chunks(content)
        
        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) > 10:  # Игнорируем очень короткие чанки
                knowledge_base.append({
                    'doc_id': f"{doc.get('filename', 'doc')}_{i}",
                    'document_title': doc['title'],
                    'document_url': doc['url'],
                    'document_type': doc.get('file_type', 'UNKNOWN'),
                    'chunk_text': chunk,
                    'chunk_number': i,
                    'metadata': metadata,
                    'source': 'beltelecom.by',
                    'content_length': len(content)
                })
    
    return knowledge_base

def extract_metadata(text):
    """Извлечение метаданных с улучшенными паттернами"""
    metadata = {
        'document_number': None,
        'approval_date': None,
        'effective_date': None,
        'approving_authority': 'Белтелеком',
        'status': 'действующий',
        'document_type': None
    }
    
    # Поиск номера документа
    number_patterns = [
        r'№\s*([\d\-–—]+[А-ЯЁA-Z]*)',
        r'номер[:\s]+([\d\-–—/]+)',
        r'№\s*(\d+[-\s]*(?:ОД|П|РП|СМ)*)'
    ]
    
    for pattern in number_patterns:
        match = re.search(pattern, text[:2000], re.IGNORECASE)
        if match:
            metadata['document_number'] = match.group(1)
            break
    
    # Поиск дат
    date_pattern = r'\b(\d{1,2}[\.\/]\d{1,2}[\.\/]\d{4})\b'
    dates = re.findall(date_pattern, text[:3000])
    if dates:
        metadata['approval_date'] = dates[0]
        if len(dates) > 1:
            metadata['effective_date'] = dates[1]
    
    # Определение типа документа
    doc_types = {
        'правил': 'Правила',
        'положен': 'Положение', 
        'инструкц': 'Инструкция',
        'указ': 'Указ',
        'постановлен': 'Постановление',
        'приказ': 'Приказ',
        'договор': 'Договор'
    }
    
    for pattern, doc_type in doc_types.items():
        if pattern in text[:500].lower():
            metadata['document_type'] = doc_type
            break
    
    return metadata

def split_into_chunks(text, chunk_size=400, overlap=80):
    """Улучшенная разбивка на чанки"""
    sentences = re.split(r'[.!?]+', text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += sentence + ". "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    # Объединяем слишком короткие чанки
    merged_chunks = []
    i = 0
    while i < len(chunks):
        if i < len(chunks) - 1 and len(chunks[i]) < 100:
            merged = chunks[i] + " " + chunks[i+1]
            merged_chunks.append(merged)
            i += 2
        else:
            merged_chunks.append(chunks[i])
            i += 1
    
    return merged_chunks

# Основной скрипт с обработкой уже скачанных файлов
if __name__ == "__main__":
    parser = BelarusTelecomParser()
    
    print("🔄 ПРОВЕРКА СКАЧАННЫХ ДОКУМЕНТОВ...")
    print("=" * 60)
    
    # Проверяем существующие документы в папке
    documents_dir = "documents/"
    if os.path.exists(documents_dir):
        existing_files = os.listdir(documents_dir)
        print(f"📁 Найдено файлов в папке documents/: {len(existing_files)}")
        
        # Создаем информацию о существующих файлах
        existing_docs = []
        for filename in existing_files:
            if filename.endswith(('.pdf', '.doc', '.docx', '.txt')):
                existing_docs.append({
                    'title': filename,
                    'filename': filename,
                    'local_path': os.path.join(documents_dir, filename),
                    'file_type': filename.split('.')[-1].upper(),
                    'url': f"file://{os.path.abspath(os.path.join(documents_dir, filename))}"
                })
        
        # Обрабатываем существующие файлы
        processed_docs = parser.process_downloaded_documents(existing_docs)
        
        # Создаем базу знаний
        knowledge_base = create_knowledge_base(processed_docs)
        
        # Сохраняем результаты
        df = pd.DataFrame(knowledge_base)
        output_file = 'beltelecom_knowledge_base_processed.csv'
        df.to_csv(output_file, index=False, encoding='utf-8')
        
        print(f"\n📊 ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ:")
        print(f"✅ Обработано документов: {len(processed_docs)}")
        print(f"📝 Создано чанков: {len(knowledge_base)}")
        print(f"💾 Сохранено в: {output_file}")
        
        # Статистика по типам файлов
        if knowledge_base:
            file_types = df['document_type'].value_counts()
            print(f"📄 Типы документов:\n{file_types}")
    else:
        print("❌ Папка documents/ не существует. Запустите парсер сначала.")