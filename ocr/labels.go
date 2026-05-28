package ocr

import (
	"bufio"
	"os"
	"strings"
)

// LoadLabels загружает словарь из текстового файла построчно.
// Автоматически резервирует индекс 0 под "blank" для CTC-декодера.
func LoadLabels(path string) ([]string, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	// ВАЖНО: Резервируем индекс 0 под CTC-blank (пустышку).
	// Теперь индексы из ONNX модели (1, 2, 3...) будут строго 
	// соответствовать строкам файла (1-я строка, 2-я строка...).
	labels := []string{"blank"}

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := scanner.Text()
		
		// Удаляем только Windows-возврат каретки \r, если он есть.
		// Сам пробел (если строка состоит из одного пробела) НЕ ТРОГАЕМ!
		line = strings.ReplaceAll(line, "\r", "")
		
		labels = append(labels, line)
	}

	if err := scanner.Err(); err != nil {
		return nil, err
	}

	return labels, nil
}