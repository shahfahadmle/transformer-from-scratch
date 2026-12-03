import re
import string
import unicodedata
from typing import Literal,Optional

class TextProcessor:
    def __init__(
        self,
        lang:Optional[Literal['eng','ur']],
        normalization: bool = True,
        lower_case: bool = True,
        norm_ws: bool = True,
        punc: bool = True,
        remove_html: bool = True,
        remove_url: bool = True,
    ):
        self.lang=lang
        self.normalization = normalization
        self.lower_case = lower_case
        self.norm_ws = norm_ws
        self.punc = punc
        self.remove_html = remove_html
        self.remove_url = remove_url

        # Pre-compile regexes for better performance on large datasets
        self._ws_re = re.compile(r'\s+')
        self._html_re = re.compile(r'<[^>]+>')
        self._url_re = re.compile(r'https?://\S+|www\.\S+')
        self._punc_re = re.compile(f'[{re.escape(string.punctuation)}]')

    def validate_text(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("Input text must be string")
        return text

    def text_normalization(self, text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    def remove_html_tags(self, text: str) -> str:
        return self._html_re.sub(' ', text)

    def remove_urls(self, text: str) -> str:
        return self._url_re.sub(' ', text)

    def remove_punctuation(self, text: str) -> str:
        return self._punc_re.sub(' ', text)

    def white_space_norm(self, text: str) -> str:
        return self._ws_re.sub(' ', text).strip()

    def process(self, text: str) -> str:
        text = self.validate_text(text)
        if self.lang=='en':

            if self.normalization:
                text = self.text_normalization(text)
            if self.remove_html:
                text = self.remove_html_tags(text)
            if self.remove_url:
                text = self.remove_urls(text)
            if self.lower_case:
                text = text.lower()
            if self.punc:
                text = self.remove_punctuation(text)
            if self.norm_ws:
                text = self.white_space_norm(text)
        if self.lang=='ur':
            if self.normalization:
                text = self.text_normalization(text)
            if self.remove_html:
                text = self.remove_html_tags(text)
            if self.remove_url:
                text = self.remove_urls(text)
            if self.norm_ws:
                text = self.white_space_norm(text)

        return text
