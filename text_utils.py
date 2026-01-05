import io
import re
from collections import Counter
from typing import List, Tuple
from bs4 import BeautifulSoup
import docx

# 简单的停用词表（可扩展）
STOP_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", 
    "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his", 
    "by", "from", "they", "we", "say", "her", "she", "or", "an", "will", "my", 
    "one", "all", "would", "there", "their", "what", "so", "up", "out", "if", 
    "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", 
    "time", "no", "just", "him", "know", "take", "people", "into", "year", "your", 
    "good", "some", "could", "them", "see", "other", "than", "then", "now", "look", 
    "only", "come", "its", "over", "think", "also", "back", "after", "use", "two", 
    "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", 
    "any", "these", "give", "day", "most", "us", "is", "are", "was", "were", "been",
    "has", "had", "does", "did", "am"
}

def extract_text_from_file(file_obj, filename: str) -> str:
    """从不同格式的文件对象中提取纯文本"""
    ext = filename.split('.')[-1].lower()
    text = ""

    try:
        if ext == 'txt':
            text = file_obj.read().decode('utf-8', errors='ignore')
        
        elif ext == 'docx':
            doc = docx.Document(file_obj)
            text = "\n".join([para.text for para in doc.paragraphs])
            
        elif ext in ['html', 'htm']:
            soup = BeautifulSoup(file_obj.read(), 'html.parser')
            text = soup.get_text(separator=' ')
            
        elif ext == 'tex':
            # 简单的 TeX 清洗，去除命令
            content = file_obj.read().decode('utf-8', errors='ignore')
            # 移除注释
            content = re.sub(r'%.*', '', content)
            # 尝试提取正文（非常基础的正则，仅供演示）
            text = content
            
        else:
            # 尝试作为纯文本读取
            text = file_obj.read().decode('utf-8', errors='ignore')

    except Exception as e:
        print(f"Error parsing {filename}: {e}")
        return ""

    return text

def process_text_content(text: str, min_len: int = 3, top_k: int = 200) -> List[str]:
    """清洗文本并提取高频词"""
    # 1. 转小写
    text = text.lower()
    
    # 2. 正则提取单词 (仅保留字母)
    words = re.findall(r'\b[a-z]+\b', text)
    
    # 3. 过滤
    filtered_words = [
        w for w in words 
        if len(w) > min_len and w not in STOP_WORDS
    ]
    
    # 4. 统计词频
    counter = Counter(filtered_words)
    
    # 5. 返回前 K 个高频词（按频率加权返回列表？还是只返回唯一的词？）
    # 为了让 Mosaic 更丰富，我们通常希望高频词出现概率更高。
    # 但 typography_mosaic.py 内部已经有加权逻辑了（基于 text_source_mode="list" 时的 list 长度？）
    # 原有逻辑其实是：text_list 里的词会被随机抽取。
    # 如果我们返回一个包含重复项的列表（按频率），那 random.choice 自然会选到高频词。
    # 如果我们返回 unique list，那就需要 typography_mosaic 内部去处理权重。
    
    # 策略：返回 unique 的 top_k 单词列表。让用户在生成时由程序随机选择。
    # 为了保持简单，我们这里只返回 unique 的词。
    
    most_common = counter.most_common(top_k)
    return [word for word, count in most_common]

def get_combined_word_list(uploaded_files, min_len, top_k) -> List[str]:
    """处理多个上传文件并合并结果"""
    full_text = ""
    for uploaded_file in uploaded_files:
        # Streamlit 的 uploaded_file 每次 read 后指针会到底，如果多次读取需要 seek(0)
        uploaded_file.seek(0)
        text = extract_text_from_file(uploaded_file, uploaded_file.name)
        full_text += text + "\n"
    
    return process_text_content(full_text, min_len, top_k)
