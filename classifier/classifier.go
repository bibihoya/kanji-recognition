package classifier

import (
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	_ "image/png"
	_ "image/png"
	"math"
	//"os"

	//"os"

	ort "github.com/yalue/onnxruntime_go"
)

// KanjiClassifier загружает модель ETL8G и умеет распознавать один иероглиф
type KanjiClassifier struct {
	session *ort.AdvancedSession
	labels  []string
	input   *ort.Tensor[float32]
	output  *ort.Tensor[float32]
}

// NewKanjiClassifier инициализирует ONNX Runtime, загружает модель и словарь
func NewKanjiClassifier(modelPath, labelsPath string) (*KanjiClassifier, error) {
	// Загружаем метки
	labels, err := loadLabels(labelsPath)
	if err != nil {
		return nil, fmt.Errorf("load labels: %w", err)
	}
	if len(labels) != 956 {
		return nil, fmt.Errorf("ожидалось 956 меток, получено %d", len(labels))
	}

	// Инициализируем ONNX
	if err := ort.InitializeEnvironment(); err != nil {
		return nil, fmt.Errorf("init onnx: %w", err)
	}

	// Входной тензор: 1x4096 (64*64)
	inputShape := ort.NewShape(1, 4096)
	inputTensor, err := ort.NewEmptyTensor[float32](inputShape)
	if err != nil {
		ort.DestroyEnvironment()
		return nil, fmt.Errorf("create input tensor: %w", err)
	}

	// Выходной тензор: 1x956
	outputShape := ort.NewShape(1, 956)
	outputTensor, err := ort.NewEmptyTensor[float32](outputShape)
	if err != nil {
		inputTensor.Destroy()
		ort.DestroyEnvironment()
		return nil, fmt.Errorf("create output tensor: %w", err)
	}

	// Создаём сессию. Имена входов/выходов должны соответствовать модели.
	// Мы ранее выяснили: вход – 'onnx::Gemm_0', выход – '15'.
	session, err := ort.NewAdvancedSession(
		modelPath,
		[]string{"onnx::Gemm_0"}, []string{"15"},
		[]ort.Value{inputTensor}, []ort.Value{outputTensor},
		nil,
	)
	if err != nil {
		inputTensor.Destroy()
		outputTensor.Destroy()
		ort.DestroyEnvironment()
		return nil, fmt.Errorf("create session: %w", err)
	}

	return &KanjiClassifier{
		session: session,
		labels:  labels,
		input:   inputTensor,
		output:  outputTensor,
	}, nil
}

// Recognize принимает изображение (любого размера, RGB/Gray)
// и возвращает распознанный иероглиф.
func (c *KanjiClassifier) Recognize(img image.Image) (string, error) {
	// 1. Предобработка до плоского массива 4096 float32
	data, err := preprocessForETL8G(img)
	if err != nil {
		return "", fmt.Errorf("preprocess: %w", err)
	}

	// 2. Копируем данные во входной тензор
	inputData := c.input.GetData()
	if len(inputData) != len(data) {
		return "", fmt.Errorf("несоответствие размера тензора: %d vs %d", len(inputData), len(data))
	}
	copy(inputData, data)

	// 3. Запускаем инференс
	if err := c.session.Run(); err != nil {
		return "", fmt.Errorf("inference: %w", err)
	}

	// 4. Получаем выход и находим индекс максимума
	outputData := c.output.GetData()
	maxIdx := 0
	maxVal := outputData[0]
	for i := 1; i < len(outputData); i++ {
		if outputData[i] > maxVal {
			maxVal = outputData[i]
			maxIdx = i
		}
	}

	if maxIdx < 0 || maxIdx >= len(c.labels) {
		return "", fmt.Errorf("индекс %d вне диапазона меток", maxIdx)
	}

	return c.labels[maxIdx], nil
}

// Close освобождает ресурсы
func (c *KanjiClassifier) Close() {
	if c.session != nil {
		c.session.Destroy()
	}
	if c.input != nil {
		c.input.Destroy()
	}
	if c.output != nil {
		c.output.Destroy()
	}
	ort.DestroyEnvironment()
}

// preprocessForETL8G преобразует любое изображение в массив 64x64 grayscale,
// нормализованный и инвертированный согласно ожиданиям модели.
// Модель обучалась на чёрном тексте на белом фоне.
// Мы приводим к виду: фон = 0.0, текст = 1.0.
func preprocessForETL8G(img image.Image) ([]float32, error) {
	srcBounds := img.Bounds()
	srcW, srcH := srcBounds.Dx(), srcBounds.Dy()

	// Создаём квадратное полотно 64x64, залитое белым (255)
	dst := image.NewGray(image.Rect(0, 0, 64, 64))
	// Заливка белым
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			dst.SetGray(x, y, color.Gray{Y: 255})
		}
	}

	// Масштабирование с сохранением пропорций
	scale := math.Min(64.0/float64(srcW), 64.0/float64(srcH))
	newW := int(float64(srcW) * scale)
	newH := int(float64(srcH) * scale)

	offX := (64 - newW) / 2
	offY := (64 - newH) / 2

	for y := 0; y < newH; y++ {
		for x := 0; x < newW; x++ {
			srcX := int(float64(x) / scale)
			srcY := int(float64(y) / scale)
			r, g, b, _ := img.At(srcBounds.Min.X+srcX, srcBounds.Min.Y+srcY).RGBA()
			gray := uint8(0.299*float64(r>>8) + 0.587*float64(g>>8) + 0.114*float64(b>>8))
			dst.SetGray(offX+x, offY+y, color.Gray{Y: gray})
		}
	}

	// === ДЕБАГ: сохраняем итоговое серое изображение 64x64 ===
	if err := saveDebugImage(dst, "debug_preprocess.png"); err != nil {
		fmt.Printf("WARN: не удалось сохранить debug_preprocess.png: %v\n", err)
	}

	// Преобразуем в плоский массив float32
	data := make([]float32, 64*64)
	// ВАРИАНТ 1 (текущий): инвертируем (белый фон=0, чёрный текст=1)
	//for i := 0; i < 64*64; i++ {
	//	data[i] = 1.0 - float32(dst.Pix[i])/255.0
	//}
	// ВАРИАНТ 2 (если не поможет): без инверсии
	idx := 0
	// Стандартный Row-Major (Y затем X). Если не работает, попробуй поменять циклы местами (X затем Y)
	for y := 0; y < 64; y++ {
    	for x := 0; x < 64; x++ {
        // Достаем пиксель гарантированно по координатам
        grayColor := dst.GrayAt(x, y)
        
        // ВАЖНО: попробуй оба варианта (с инверсией и без) здесь:
        // Вариант с инверсией (Фон 0, Текст 1):
        data[idx] = 1.0 - (float32(grayColor.Y) / 255.0)
        
        idx++
    }
}

	// === ДЕБАГ: печатаем несколько значений ===
	fmt.Println("DEBUG первые 10 значений тензора (после инверсии):")
	for i := 0; i < 10; i++ {
		fmt.Printf("%.4f ", data[i])
	}
	fmt.Println()

	return data, nil
}

// Вспомогательная функция сохранения (добавьте в тот же файл)
// func saveDebugImage(img *image.Gray, filename string) error {
// 	f, err := os.Create(filename)
// 	if err != nil {
// 		return err
// 	}
// 	defer f.Close()
// 	return png.Encode(f, img)
// }
