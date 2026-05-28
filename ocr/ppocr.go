package ocr

import (
	"fmt"
	"image"
	"image/color"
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

	// === ДЕБАГМАСКА: Сохраняем то, что реально увидела модель детекции ===
	detMaskImg := image.NewGray(image.Rect(0, 0, 640, 640))
	for y := 0; y < 640; y++ {
		for x := 0; x < 640; x++ {
			val := output[y*640+x]
			// Переводим float32 [0, 1] в байты [0, 255]
			if val < 0 {
				val = 0
			}
			if val > 1 {
				val = 1
			}
			detMaskImg.SetGray(x, y, color.Gray{Y: uint8(val * 255.0)})
		}
	}
	// Используем уже готовую у тебя функцию (только приведем тип к image.Gray если нужно,
	// или сделай обертку над функцией сохранения)
	// Сделаем быстрое сохранение:
	fDebug, _ := os.Create("debug_det_mask.png")
	png.Encode(fDebug, detMaskImg)
	fDebug.Close()
	// output — это маска 640x640
	// Находим bounding box для всех пикселей с уверенностью > threshold
	threshold := float32(0.05)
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
// preprocessRec подготавливает фрагмент для распознавания
// preprocessRec подготавливает фрагмент для распознавания
func (e *OCREngine) preprocessRec(img image.Image, box detectBox) error {
	srcW, srcH := box.W, box.H
	if srcW <= 0 || srcH <= 0 {
		return fmt.Errorf("invalid box size: %dx%d", srcW, srcH)
	}

	// 1. Вырезаем фрагмент из оригинального изображения
	// (Используем твой или мой более ранний код прямого чтения пикселей,
	// но сначала создадим промежуточный вырезанный кадр)
	subImg := image.NewRGBA(image.Rect(0, 0, srcW, srcH))
	for y := 0; y < srcH; y++ {
		for x := 0; x < srcW; x++ {
			subImg.Set(x, y, img.At(box.X+x, box.Y+y))
		}
	}

	// 2. АВТОПОВОРОТ ДЛЯ ВЕРТИКАЛЬНОГО ТЕКСТА
	// Если высота больше ширины (с небольшим запасом, например H > W * 1.2),
	// разворачиваем картинку на 90 градусов по часовой стрелке.
	var preparedImg image.Image = subImg
	if srcH > int(float64(srcW)*1.2) {
		fmt.Println("DEBUG REC: Обнаружен вертикальный текст! Поворачиваю на 90°...")
		rotated := image.NewRGBA(image.Rect(0, 0, srcH, srcW)) // меняем W и H местами
		for y := 0; y < srcH; y++ {
			for x := 0; x < srcW; x++ {
				// Поворот на 90 градусов по часовой стрелке:
				rotated.Set(srcH-1-y, x, subImg.At(x, y))
			}
		}
		preparedImg = rotated
		// Меняем локальные размеры местами для последующего масштабирования
		srcW, srcH = srcH, srcW
	}

	// 3. Дальше идет стандартный процесс масштабирования к 48x320
	scale := 48.0 / float64(srcH)
	newW := int(float64(srcW) * scale)
	newH := 48

	if newW > 320 {
		scale = 320.0 / float64(srcW)
		newW = 320
		newH = int(float64(srcH) * scale)
	}
	newW = (newW + 3) / 4 * 4

	canvas := image.NewRGBA(image.Rect(0, 0, 320, 48))

	// Заполняем canvas белым или черным фоном (в зависимости от модели,
	// попробуй сначала черный (0), если дебажная картинка распознавания в оригинале на черном)
	// PP-OCR Rec обычно обучается на белом фоне текста, давай заполним белым:
	for y := 0; y < 48; y++ {
		for x := 0; x < 320; x++ {
			canvas.Set(x, y, color.RGBA{255, 255, 255, 255})
		}
	}

	offX := (320 - newW) / 2
	offY := (48 - newH) / 2

	for y := 0; y < newH; y++ {
		for x := 0; x < newW; x++ {
			sx := int(float64(x) / scale)
			sy := int(float64(y) / scale)
			if sx >= srcW {
				sx = srcW - 1
			}
			if sy >= srcH {
				sy = srcH - 1
			}
			canvas.Set(offX+x, offY+y, preparedImg.At(sx, sy))
		}
	}

	// 4. Пакуем в тензор (с твоей текущей нормализацией)
	data := e.recInput.GetData()
	idx := 0
	channels := []int{0, 1, 2} // RGB

	// Используем нормализацию PP-OCR Rec [-1, 1]: (v - 0.5)/0.5
	for _, c := range channels {
		for y := 0; y < 48; y++ {
			for x := 0; x < 320; x++ {
				r, g, b, _ := canvas.At(x, y).RGBA()
				var val float32
				switch c {
				case 0:
					val = float32(r>>8) / 255.0
				case 1:
					val = float32(g>>8) / 255.0
				case 2:
					val = float32(b>>8) / 255.0
				}
				data[idx] = (val - 0.5) / 0.5
				idx++
			}
		}
	}

	// Сохраняем для визуального контроля
	saveImage(canvas, "debug_rec_input.png")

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
// transformBox переводит координаты из пространства детекции (640x640)
// в координаты исходного изображения и добавляет безопасный отступ.
func (e *OCREngine) transformBox(box detectBox) detectBox {
	// 1. Снимаем центрирование и масштабирование
	x := int((float64(box.X) - float64(e.detOffX)) / e.detScale)
	y := int((float64(box.Y) - float64(e.detOffY)) / e.detScale)
	w := int(float64(box.W) / e.detScale)
	h := int(float64(box.H) / e.detScale)

	// 2. ДОБАВЛЯЕМ PADDING (Безопасный отступ во все стороны)
	// Для иероглифов очень важно, чтобы штрихи не касались краев тензора.
	// Возьмем 10% от высоты бокса в качестве динамического отступа, но не менее 4 пикселей.
	padding := int(float64(h) * 0.10)
	if padding < 4 {
		padding = 4
	}

	x -= padding
	y -= padding
	w += padding * 2
	h += padding * 2

	// 3. Ограничиваем размерами исходного изображения (защита от вылета за границы)
	if x < 0 {
		w += x // уменьшаем ширину на величину вылета, чтобы maxX не сдвинулся
		x = 0
	}
	if y < 0 {
		h += y // уменьшаем высоту на величину вылета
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
