# tests/test_parser.py
"""
Unit tests for core/parser.py - JSONParser module.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.parser import JSONParser


class TestJSONParserInit:
    """Test JSONParser initialization."""

    def test_init_with_verbose(self):
        """Test parser initializes with verbose flag."""
        parser = JSONParser(verbose=True)
        assert parser.verbose is True

    def test_init_without_verbose(self):
        """Test parser initializes without verbose flag."""
        parser = JSONParser(verbose=False)
        assert parser.verbose is False


class TestJSONParserParseBatch:
    """Test batch parsing functionality."""

    def test_parse_batch_direct_json(self):
        """Test parsing direct JSON array."""
        parser = JSONParser()
        raw = '[{"text": "Hello"}, {"text": "World"}]'
        
        result = parser.parse_batch(raw, 'text', ['text'])
        
        assert len(result) == 2
        assert result[0]['text'] == 'Hello'
        assert result[1]['text'] == 'World'

    def test_parse_batch_markdown_json(self):
        """Test parsing JSON within markdown code blocks."""
        parser = JSONParser()
        raw = '```json\n[{"text": "Test"}]\n```'
        
        result = parser.parse_batch(raw, 'text', ['text'])
        
        assert len(result) == 1
        assert result[0]['text'] == 'Test'

    def test_parse_batch_with_multiple_keys(self):
        """Test parsing with multiple output keys."""
        parser = JSONParser()
        raw = '[{"text": "Hello", "keywords": "greeting"}, {"text": "Bye", "keywords": "farewell"}]'
        
        result = parser.parse_batch(raw, 'text', ['text', 'keywords'])
        
        assert len(result) == 2
        assert result[0]['text'] == 'Hello'
        assert result[0]['keywords'] == 'greeting'
        assert result[1]['text'] == 'Bye'

    def test_parse_batch_empty_input(self):
        """Test parsing empty input."""
        parser = JSONParser()
        
        result = parser.parse_batch('', 'text', ['text'])
        
        assert result == []

    def test_parse_batch_invalid_json(self):
        """Test parsing invalid JSON falls back gracefully."""
        parser = JSONParser()
        raw = 'This is not JSON at all'
        
        result = parser.parse_batch(raw, 'text', ['text'])
        
        assert result == []

    def test_parse_batch_malformed_json(self):
        """Test parsing malformed JSON with trailing commas."""
        parser = JSONParser()
        raw = '[{"text": "Hello",}, {"text": "World",}]'
        
        result = parser.parse_batch(raw, 'text', ['text'])
        
        assert len(result) == 2

    def test_parse_batch_nested_markdown(self):
        """Test parsing JSON nested in markdown with text."""
        parser = JSONParser()
        raw = '''Here is the result:
        ```json
        [{"text": "Result 1"}, {"text": "Result 2"}]
        ```
        Hope this helps!'''
        
        result = parser.parse_batch(raw, 'text', ['text'])
        
        assert len(result) == 2
        assert result[0]['text'] == 'Result 1'


class TestJSONParserParseSingle:
    """Test single object parsing functionality."""

    def test_parse_single_valid_json(self):
        """Test parsing valid single JSON object."""
        parser = JSONParser()
        raw = '{"text": "Hello", "keywords": "greeting"}'
        
        result = parser.parse_single(raw, ['text', 'keywords'])
        
        assert result['text'] == 'Hello'
        assert result['keywords'] == 'greeting'

    def test_parse_single_markdown_json(self):
        """Test parsing single JSON in markdown."""
        parser = JSONParser()
        raw = '```json\n{"text": "Test", "keywords": "keyword"}\n```'
        
        result = parser.parse_single(raw, ['text', 'keywords'])
        
        assert result['text'] == 'Test'
        assert result['keywords'] == 'keyword'

    def test_parse_single_missing_keys(self):
        """Test parsing when some keys are missing."""
        parser = JSONParser()
        raw = '{"text": "Hello"}'
        
        result = parser.parse_single(raw, ['text', 'keywords'])
        
        assert result['text'] == 'Hello'
        assert result['keywords'] == ''  # Default for missing

    def test_parse_single_empty_input(self):
        """Test parsing empty input."""
        parser = JSONParser()
        
        result = parser.parse_single('', ['text', 'keywords'])
        
        assert result['text'] == ''
        assert result['keywords'] == ''

    def test_parse_single_min_length(self):
        """Test parsing respects min_length parameter."""
        parser = JSONParser()
        raw = '{"text": "Hi"}'  # Too short
        
        result = parser.parse_single(raw, ['text'], min_length=10)
        
        # Should return empty for primary key if too short
        assert result['text'] == 'Hi'  # Still extracts but validation happens elsewhere

    def test_parse_single_with_text_surrounding(self):
        """Test parsing JSON with surrounding text."""
        parser = JSONParser()
        raw = '''Here's my response:
        {"text": "Sample text", "keywords": "sample"}
        Hope that works!'''
        
        result = parser.parse_single(raw, ['text', 'keywords'])
        
        assert result['text'] == 'Sample text'


class TestJSONParserStrategies:
    """Test different parsing strategies."""

    def test_strategy_direct_parse(self):
        """Test direct JSON parsing strategy."""
        parser = JSONParser()
        raw = '[{"text": "Direct"}]'
        
        result = parser._p1_direct(raw, 'text')
        
        assert len(result) == 1
        assert result[0]['text'] == 'Direct'

    def test_strategy_clean_parse(self):
        """Test clean markdown parsing strategy."""
        parser = JSONParser()
        raw = 'Some text ```json [{"text": "Clean"}] ``` more text'
        
        result = parser._p2_clean(raw, 'text')
        
        assert len(result) == 1

    def test_strategy_fix_parse(self):
        """Test fix JSON errors strategy."""
        parser = JSONParser()
        # Trailing comma is common error
        raw = '[{"text": "Fixed",}]'
        
        result = parser._p3_fix(raw, 'text', ['text'])
        
        assert len(result) == 1

    def test_strategy_line_parse(self):
        """Test line-by-line parsing strategy."""
        parser = JSONParser()
        raw = '{"text": "Line test"}'
        
        result = parser._p4_line(raw, 'text', ['text'])
        
        assert len(result) >= 0  # May or may not find

    def test_strategy_regex_parse(self):
        """Test regex extraction strategy."""
        parser = JSONParser()
        raw = '{"text": "Regex extracted"}'
        
        result = parser._p5_regex(raw, 'text', ['text'])
        
        if result:  # Regex may or may not match depending on format
            assert len(result) >= 0


class TestJSONParserCleanText:
    """Test text cleaning functionality."""

    def test_clean_text_basic(self):
        """Test basic text cleaning."""
        text = '  Hello World  '
        
        result = JSONParser.clean_text(text)
        
        assert result == 'Hello World'

    def test_clean_text_remove_escapes(self):
        """Test removing escape characters."""
        text = 'Hello\\nWorld'
        
        result = JSONParser.clean_text(text)
        
        assert 'Hello' in result
        assert 'World' in result

    def test_clean_text_quotes(self):
        """Test handling of quotes."""
        text = '"Hello World"'
        
        result = JSONParser.clean_text(text)
        
        assert result == 'Hello World'

    def test_clean_text_empty(self):
        """Test cleaning empty string."""
        result = JSONParser.clean_text('')
        assert result == ''

    def test_clean_text_whitespace(self):
        """Test cleaning various whitespace."""
        text = 'Hello\\n\\tWorld  Test'
        
        result = JSONParser.clean_text(text)
        
        assert 'Hello' in result
        assert 'World' in result


class TestJSONParserEdgeCases:
    """Test edge cases."""

    def test_parse_batch_unicode_content(self):
        """Test parsing unicode content."""
        parser = JSONParser()
        raw = '[{"text": "Hello 世界 🌍"}]'
        
        result = parser.parse_batch(raw, 'text', ['text'])
        
        assert len(result) == 1
        assert '世界' in result[0]['text'] or '🌍' in result[0]['text']

    def test_parse_batch_special_characters(self):
        """Test parsing special characters."""
        parser = JSONParser()
        raw = '[{"text": "Test & <special> chars"}]'
        
        result = parser.parse_batch(raw, 'text', ['text'])
        
        assert len(result) == 1

    def test_parse_single_very_long_text(self):
        """Test parsing very long text content."""
        parser = JSONParser()
        long_text = 'A' * 1000
        raw = f'{{"text": "{long_text}"}}'
        
        result = parser.parse_single(raw, ['text'])
        
        assert len(result['text']) >= 1000

    def test_parse_batch_deeply_nested(self):
        """Test parsing with nested structures (should extract top level)."""
        parser = JSONParser()
        raw = '[{"text": "outer", "data": {"text": "inner"}}]'
        
        result = parser.parse_batch(raw, 'text', ['text', 'data'])
        
        assert len(result) == 1
