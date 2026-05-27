package ocr

import (
	"fmt"
	"image"
	_ "image/jpeg"
	"image/png"
	"math"
	"os"

	ort "github.com/yalue/onnxruntime_go"
)

type OCREngine struct {
	detSession *ort.AdvancedSession
	recSession *ort.AdvancedSession
	labels     []string
	detInput   *ort.Tensor[float32]
	detOutput  *ort.Tensor[float32]
	recInput   *ort.Tensor[float32]
	recOutput  *ort.Tensor[float32]
	detScale   float64
	detOffX    int
	detOffY    int
	srcWidth   int
	srcHeight  int
}

func NewEngine(detPath, recPath, dictPath string) (*OCREngine, error) {
	fmt.Println("DEBUG: NewEngine start")

	// Загружаем словарь
	labels, err := LoadLabels(dictPath)
	if err != nil {
		return nil, fmt.Errorf("словарь: %w", err)
	}
	fmt.Println("DEBUG: словарь загружен, строк:", len(labels))

	// Инициализируем ONNX Runtime
	err = ort.InitializeEnvironment()
	if err != nil {
		return nil, fmt.Errorf("onnx env: %w", err)
	}
	fmt.Println("DEBUG: ONNX env ok")

	// Создаём входной тензор детекции: 1x3x640x640
	detInputShape := ort.NewShape(1, 3, 640, 640)
	detInputTensor, err := ort.NewEmptyTensor[float32](detInputShape)
	if err != nil {
		return nil, fmt.Errorf("det input tensor: %w", err)
	}

	// Выход детекции — форма зависит от модели, но обычно 1x6300x4
	detOutputShape := ort.NewShape(1, 1, 640, 640)
	detOutputTensor, err := ort.NewEmptyTensor[float32](detOutputShape)
	if err != nil {
		return nil, fmt.Errorf("det output tensor: %w", err)
	}

	fmt.Println("DEBUG: загружаю det модель из:", detPath)
	// Загружаем модель детекции
	detSession, err := ort.NewAdvancedSession(detPath,
		[]string{"x"}, []string{"fetch_name_0"},
		[]ort.Value{detInputTensor}, []ort.Value{detOutputTensor}, nil)
	if err != nil {
		return nil, fmt.Errorf("det session: %w", err)
	}
	fmt.Println("DEBUG: det модель загружена")

	// Входной тензор распознавания: 1x3x48x320
	recInputShape := ort.NewShape(1, 3, 48, 320)
	recInputTensor, err := ort.NewEmptyTensor[float32](recInputShape)
	if err != nil {
		return nil, fmt.Errorf("rec input tensor: %w", err)
	}

	recOutputShape := ort.NewShape(1, 40, 18385)
	recOutputTensor, err := ort.NewEmptyTensor[float32](recOutputShape)
	if err != nil {
		return nil, fmt.Errorf("rec output tensor: %w", err)
	}

	// Загружаем модель распознавания
	fmt.Println("DEBUG: загружаю rec модель из:", recPath)
	recSession, err := ort.NewAdvancedSession(recPath,
		[]string{"x"}, []string{"fetch_name_0"},
		[]ort.Value{recInputTensor}, []ort.Value{recOutputTensor}, nil)
	if err != nil {
		return nil, fmt.Errorf("rec session: %w", err)
	}
	fmt.Println("DEBUG: rec модель загружена")

	return &OCREngine{
		detSession: detSession,
		recSession: recSession,
		labels:     labels,
		detInput:   detInputTensor,
		detOutput:  detOutputTensor,
		recInput:   recInputTensor,
		recOutput:  recOutputTensor,
	}, nil
}

// preprocessDet подготавливает изображение для детекции
func (e *OCREngine) preprocessDet(img image.Image) error {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	scale := 640.0 / math.Max(float64(w), float64(h))
	newW, newH := int(float64(w)*scale), int(float64(h)*scale)

	// Создаём холст 640x640, заполненный чёрным (0)
	canvas := image.NewRGBA(image.Rect(0, 0, 640, 640))

	// Размещаем изображение по центру
	offX := (640 - newW) / 2
	offY := (640 - newH) / 2

	e.detScale = scale
	e.detOffX = offX
	e.detOffY = offY
	e.srcWidth = w
	e.srcHeight = h

	for y := 0; y < newH; y++ {
		for x := 0; x < newW; x++ {
			srcX := int(float64(x) / scale)
			srcY := int(float64(y) / scale)
			canvas.Set(offX+x, offY+y, img.At(srcX, srcY))
		}
	}

	// Заполняем тензор в формате CHW, нормализация [0, 1]
	data := e.detInput.GetData()
	idx := 0
	// Порядок каналов: BGR (как в OpenCV/PaddleOCR)
	channels := []int{2, 1, 0} // B, G, R
	for _, c := range channels {
		for y := 0; y < 640; y++ {
			for x := 0; x < 640; x++ {
				r, g, b, _ := canvas.At(x, y).RGBA()
				val := float32(0)
				switch c {
				case 0:
					val = float32(r>>8) / 255.0
				case 1:
					val = float32(g>>8) / 255.0
				case 2:
					val = float32(b>>8) / 255.0
				}
				// Средние значения ImageNet, но проще просто [0,1]
				data[idx] = val
				idx++
			}
		}
	}
	return nil
}

// detectBox описывает найденный прямоугольник с текстом
type detectBox struct {
	X, Y, W, H int
	Score      float32
}

// detect находит области с текстом
// Новая функция detect()
func (e *OCREngine) detect() ([]detectBox, error) {
	err := e.detSession.Run()
	if err != nil {
		return nil, fmt.Errorf("detect run: %w", err)
	}

	output := e.detOutput.GetData()
	fmt.Printf("DEBUG: длина выходных данных детекции: %d\n", len(output))

	// output — это маска 640x640
	// Находим bounding box для всех пикселей с уверенностью > threshold
	threshold := float32(0.1)
	minX, minY := 640, 640
	maxX, maxY := 0, 0

	found := false
	for y := 0; y < 640; y++ {
		for x := 0; x < 640; x++ {
			val := output[y*640+x]
			if val > threshold {
				found = true
				if x < minX {
					minX = x
				}
				if y < minY {
					minY = y
				}
				if x > maxX {
					maxX = x
				}
				if y > maxY {
					maxY = y
				}
			}
		}
	}

	if !found {
		return nil, fmt.Errorf("текст не найден на маске")
	}

	box := detectBox{
		X: minX, Y: minY,
		W:     maxX - minX + 1,
		H:     maxY - minY + 1,
		Score: 1.0,
	}

	fmt.Printf("DEBUG: найден 1 бокс: %+v\n", box)
	return []detectBox{box}, nil
}

// preprocessRec подготавливает фрагмент для распознавания
func (e *OCREngine) preprocessRec(img image.Image, box detectBox) error {
	// 1. Вырезаем область текста из исходного изображения
	// Используем SubImage для получения прямоугольника с текстом
	cropped := img.(interface {
		SubImage(r image.Rectangle) image.Image
	}).SubImage(image.Rect(box.X, box.Y, box.X+box.W, box.Y+box.H))

	// 2. Масштабируем фрагмент с сохранением пропорций, чтобы высота стала 48 пикселей
	//    Ширина вычисляется пропорционально
	bounds := cropped.Bounds()
	srcW, srcH := bounds.Dx(), bounds.Dy()
	scale := 48.0 / float64(srcH) // коэфф. масштабирования по высоте
	newW := int(float64(srcW) * scale)
	newH := 48

	// На всякий случай ограничиваем ширину, если она получилась больше 320
	if newW > 320 {
		scale = 320.0 / float64(srcW)
		newW = 320
		newH = int(float64(srcH) * scale)
	}

	// Округляем ширину до числа, кратного 4 (требование модели)
	newW = (newW + 3) / 4 * 4

	// 3. Создаём холст 320x48, заполненный чёрным цветом (значение 0)
	canvas := image.NewRGBA(image.Rect(0, 0, 320, 48))

	// 4. Размещаем отмасштабированное изображение по центру холста
	//    Вычисляем отступы слева и сверху, чтобы картинка оказалась в центре
	offX := (320 - newW) / 2
	offY := (48 - newH) / 2

	// 5. Копируем пиксели из отмасштабированного изображения на холст
	//    Для этого просто перебираем координаты целевого изображения
	//    и вычисляем соответствующий пиксель исходного фрагмента
	for y := 0; y < newH; y++ {
		for x := 0; x < newW; x++ {
			// Находим координаты в исходном фрагменте (обратное масштабирование)
			srcX := int(float64(x) / scale)
			srcY := int(float64(y) / scale)
			// Устанавливаем пиксель на холсте со смещением
			canvas.Set(offX+x, offY+y, cropped.At(bounds.Min.X+srcX, bounds.Min.Y+srcY))
		}
	}

	// 6. Заполняем входной тензор для модели распознавания
	//    Формат: BGR (каналы в порядке 2,1,0), нормализация в [0, 1]
	data := e.recInput.GetData()
	idx := 0
	channels := []int{2, 1, 0} // B, G, R
	for _, c := range channels {
		for y := 0; y < 48; y++ {
			for x := 0; x < 320; x++ {
				r, g, b, _ := canvas.At(x, y).RGBA()
				var val float32
				switch c {
				case 0: // Blue
					val = float32(b>>8) / 255.0
				case 1: // Green
					val = float32(g>>8) / 255.0
				case 2: // Red
					val = float32(r>>8) / 255.0
				}
				data[idx] = val
				idx++
			}
		}
	}

	// Отладочная информация (оставим на время)
	fmt.Printf("DEBUG REC: src=%dx%d -> scaled=%dx%d, offset=(%d,%d)\n",
		srcW, srcH, newW, newH, offX, offY)

	// Сохраняем холст как изображение для визуальной проверки (можно закомментировать после отладки)
	if err := saveImage(canvas, "debug_rec_input.png"); err != nil {
		fmt.Printf("WARN: не удалось сохранить debug-изображение: %v\n", err)
	}

	return nil
}

// Вспомогательная функция сохранения изображения в PNG
func saveImage(img *image.RGBA, filename string) error {
	f, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, img)
}

// recognizeBox распознаёт текст в одном боксе
func (e *OCREngine) recognizeBox(img image.Image, box detectBox) (string, error) {
	err := e.preprocessRec(img, box)
	if err != nil {
		return "", err
	}

	err = e.recSession.Run()
	if err != nil {
		return "", fmt.Errorf("rec run: %w", err)
	}

	output := e.recOutput.GetData()
	fmt.Printf("DEBUG REC OUTPUT LEN: %d\n", len(output))

	var result string
	prev := -1
	numClasses := 18385
	maxSteps := 40

	// Порог уверенности для вывода символа (можно поиграться)
	//threshold := float32(0.1)

	for t := 0; t < maxSteps; t++ {
		maxIdx := 0
		maxVal := output[t*numClasses]
		for c := 1; c < numClasses; c++ {
			if output[t*numClasses+c] > maxVal {
				maxVal = output[t*numClasses+c]
				maxIdx = c
			}
		}

		// Выводим символ только если он не пустой и уверенность выше порога
		if maxIdx > 0 && maxIdx < len(e.labels) && maxIdx != prev {
			char := e.labels[maxIdx]
			// Отладочный вывод каждого шага
			fmt.Printf("DEBUG t=%d maxIdx=%d char=%q val=%.4f\n", t, maxIdx, char, maxVal)
			result += char
		}
		prev = maxIdx
	}

	fmt.Printf("DEBUG decoded text: %q\n", result)
	return result, nil
}

// Recognize — главный метод: принимает путь к файлу, возвращает текст
func (e *OCREngine) Recognize(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("открыть файл: %w", err)
	}
	defer file.Close()

	img, _, err := image.Decode(file)
	if err != nil {
		return "", fmt.Errorf("декодировать: %w", err)
	}

	// Шаг 1: предобработка для детекции
	err = e.preprocessDet(img)
	if err != nil {
		return "", fmt.Errorf("preprocess det: %w", err)
	}

	// Шаг 2: детекция
	boxes, err := e.detect()
	if err != nil {
		return "", fmt.Errorf("detect: %w", err)
	}

	if len(boxes) == 0 {
		return "", fmt.Errorf("текст не найден")
	}

	// Шаг 3: распознавание каждого бокса
	var fullText string
	for i, _ := range boxes {
		realBox := e.transformBox(boxes[i])
		text, err := e.recognizeBox(img, realBox)
		if err != nil {
			continue
		}
		if i > 0 {
			fullText += "\n"
		}
		fullText += text
	}

	return fullText, nil
}

func (e *OCREngine) Close() {
	if e.detSession != nil {
		e.detSession.Destroy()
	}
	if e.recSession != nil {
		e.recSession.Destroy()
	}
	if e.detInput != nil {
		e.detInput.Destroy()
	}
	if e.detOutput != nil {
		e.detOutput.Destroy()
	}
	if e.recInput != nil {
		e.recInput.Destroy()
	}
	if e.recOutput != nil {
		e.recOutput.Destroy()
	}
	ort.DestroyEnvironment()
}

// transformBox переводит координаты из пространства детекции (640x640)
// в координаты исходного изображения.
func (e *OCREngine) transformBox(box detectBox) detectBox {
	// Снимаем центрирование и масштабирование
	x := int((float64(box.X) - float64(e.detOffX)) / e.detScale)
	y := int((float64(box.Y) - float64(e.detOffY)) / e.detScale)
	w := int(float64(box.W) / e.detScale)
	h := int(float64(box.H) / e.detScale)

	// Ограничиваем размерами исходного изображения
	if x < 0 {
		x = 0
	}
	if y < 0 {
		y = 0
	}
	if x+w > e.srcWidth {
		w = e.srcWidth - x
	}
	if y+h > e.srcHeight {
		h = e.srcHeight - y
	}

	return detectBox{X: x, Y: y, W: w, H: h}
}
