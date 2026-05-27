package ocr

import (
    "os"
    "strings"
)

// LoadLabels загружает словарь из текстового файла и возвращает срез строк.
func LoadLabels(path string) ([]string, error) {
    data, err := os.ReadFile(path)
    if err != nil {
        return nil, err
    }
    // Разделяем на строки и убираем пустые
    return strings.Split(strings.TrimSpace(string(data)), "\n"), nil
}