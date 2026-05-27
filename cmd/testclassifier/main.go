package main

import (
	"fmt"
	"image"
	"log"
	"os"
	"path/filepath"

	"kanji-recognition/classifier"
	ort "github.com/yalue/onnxruntime_go"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Println("Использование: go run cmd/testclassifier/main.go <изображение>")
		os.Exit(1)
	}
	imagePath := os.Args[1]

	ort.SetSharedLibraryPath(filepath.Join("lib", "libonnxruntime.so"))

	modelPath := filepath.Join("model", "Kanji_ETL8G.onnx")
	labelsPath := filepath.Join("model", "labels.txt")

	kc, err := classifier.NewKanjiClassifierDebug(modelPath, labelsPath)
	if err != nil {
		log.Fatalf("Инициализация: %v", err)
	}
	defer kc.Close()

	file, err := os.Open(imagePath)
	if err != nil {
		log.Fatalf("Открыть файл: %v", err)
	}
	defer file.Close()

	img, _, err := image.Decode(file)
	if err != nil {
		log.Fatalf("Декодировать: %v", err)
	}

	fmt.Println("🚀 Запуск теста всех вариантов предобработки...")
	kc.TestAllPreprocessings(img)
}
