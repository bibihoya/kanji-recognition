package main

import (
	"fmt"
	"image/png"
	"log"
	"os"

	onnx "github.com/yalue/onnxruntime_go"
)

func main() {
	onnx.SetSharedLibraryPath("./lib/libonnxruntime.so")

	err := onnx.InitializeEnvironment()
	if err != nil {
		log.Fatalf("Ошибка инициализации окружения: %s", err)
	}
	defer onnx.DestroyEnvironment()

	inputData, err := preprocessImage("kanji_rec_test.png")
	if err != nil {
		log.Fatalf("Ошибка обработки изображения: %s", err)
	}

	inputShape := onnx.NewShape(1, 64*64)
	inputTensor, err := onnx.NewTensor(inputShape, inputData)
	if err != nil {
		log.Fatal(err)
	}
	defer inputTensor.Destroy()

	outputShape := onnx.NewShape(1, 956)
	outputTensor, err := onnx.NewEmptyTensor[float32](outputShape)
	if err != nil {
		log.Fatal(err)
	}
	defer outputTensor.Destroy()

	session, err := onnx.NewAdvancedSession("./model/kanji_ETL8G.onnx",
		[]string{"onnx::Gemm_0"}, []string{"15"},
		[]onnx.Value{inputTensor}, []onnx.Value{outputTensor}, nil)
	if err != nil {
		log.Fatalf("Ошибка создания сессии: %s", err)
	}
	defer session.Destroy()

	err = session.Run()
	if err != nil {
		log.Fatalf("Ошибка выполнения модели: %s", err)
	}

	outputData := outputTensor.GetData()
	maxIndex, maxProb := getMaxIndex(outputData)
	fmt.Printf("Распознанный класс: %d с вероятностью %f\n", maxIndex, maxProb)

}

func preprocessImage(path string) ([]float32, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	img, err := png.Decode(file)
	if err != nil {
		return nil, err
	}

	bounds := img.Bounds()
	if bounds.Dx() != 64 || bounds.Dy() != 64 {
		return nil, fmt.Errorf("изображение должно быть 64x64")
	}

	data := make([]float32, 64*64)
	idx := 0
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			r, g, b, _ := img.At(x, y).RGBA()
			gray := 0.299*float32(r>>8) + 0.587*float32(g>>8) + 0.114*float32(b>>8)
			data[idx] = gray / 255.0
			idx++
		}
	}
	return data, nil
}

func getMaxIndex(data []float32) (int, float32) {
	maxIdx := 0
	maxVal := data[0]
	for i, v := range data {
		if v > maxVal {
			maxVal = v
			maxIdx = i
		}
	}
	return maxIdx, maxVal
}
