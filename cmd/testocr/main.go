package main

import (
	"fmt"
	"log"
	"os"
	"path/filepath"

	"kanji-recognition/ocr"

	ort "github.com/yalue/onnxruntime_go"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Println("Использование: go run cmd/testocr/main.go <путь к jpeg>")
		os.Exit(1)
	}

	ort.SetSharedLibraryPath("./lib/libonnxruntime.so")

	baseDir := "."
	//cfg := ocr.Config{}
	engine, err := ocr.NewEngine(
		filepath.Join(baseDir, "model", "det.onnx"),
		filepath.Join(baseDir, "model", "rec.onnx"),
		filepath.Join(baseDir, "model", "dict.txt"),
	)
	if err != nil {
		log.Fatalf("Ошибка инициализации: %v", err)
	}
	defer engine.Close()

	text, err := engine.Recognize(os.Args[1])
	if err != nil {
		log.Fatalf("Ошибка распознавания: %v", err)
	}

	fmt.Println("=== РЕЗУЛЬТАТ ===")
	fmt.Println(text)
}
