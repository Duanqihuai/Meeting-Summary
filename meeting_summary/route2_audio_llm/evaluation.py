"""Chinese character error rate (CER), using a consistent simple normalization."""
import re
from jiwer import cer


def normalize(text):
    return re.sub(r'[^\w\u4e00-\u9fff]', '', text.lower(), flags=re.UNICODE).replace('_', '')


def calculate_cer(reference, prediction):
    ref = normalize(reference)
    if not ref:
        raise ValueError('标准转写为空，无法计算 CER')
    return round(cer(ref, normalize(prediction)), 4)
