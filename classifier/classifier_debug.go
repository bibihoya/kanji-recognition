package classifier

import (
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	"image/png"
	_ "image/png"
	"math"
	"os"

	ort "github.com/yalue/onnxruntime_go"
)

type KanjiClassifierDebug struct {
	session *ort.AdvancedSession
	labels  []string
	input   *ort.Tensor[float32]
	output  *ort.Tensor[float32]
}

func NewKanjiClassifierDebug(modelPath, labelsPath string) (*KanjiClassifierDebug, error) {
	labels, err := loadLabels(labelsPath)
	if err != nil {
		return nil, err
	}
	if len(labels) != 956 {
		return nil, fmt.Errorf("ожидалось 956 меток, получено %d", len(labels))
	}
	// Печатаем первые 5 меток для проверки
	fmt.Println("DEBUG первые 5 меток:")
	for i := 0; i < 5; i++ {
		fmt.Printf("  %d: %s\n", i, labels[i])
	}

	if err := ort.InitializeEnvironment(); err != nil {
		return nil, err
	}

	inputShape := ort.NewShape(1, 4096)
	inputTensor, err := ort.NewEmptyTensor[float32](inputShape)
	if err != nil {
		ort.DestroyEnvironment()
		return nil, err
	}

	outputShape := ort.NewShape(1, 956)
	outputTensor, err := ort.NewEmptyTensor[float32](outputShape)
	if err != nil {
		inputTensor.Destroy()
		ort.DestroyEnvironment()
		return nil, err
	}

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
		return nil, err
	}

	return &KanjiClassifierDebug{
		session: session,
		labels:  labels,
		input:   inputTensor,
		output:  outputTensor,
	}, nil
}

func (c *KanjiClassifierDebug) Close() {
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

// TestAllPreprocessings пробует разные способы подготовки данных
// TestAllPreprocessings пробует разные способы подготовки данных, включая разворот осей
func (c *KanjiClassifierDebug) TestAllPreprocessings(img image.Image) {
    // Подготовим серое изображение 64x64
    gray := preprocessToGray64(img)
    saveDebugImage(gray, "debug_gray_input.png")

    // Базовые математические формулы для пикселя
    formulas := []struct {
        name string
        fn   func(pix byte) float32
    }{
        {"[0,1] инвертированный (белый=0, чёрный=1)", func(pix byte) float32 { return 1.0 - float32(pix)/255.0 }},
        {"[0,1] прямой (белый=1, чёрный=0)", func(pix byte) float32 { return float32(pix) / 255.0 }},
        {"[-1,1] инвертированный (белый=-1, чёрный=1)", func(pix byte) float32 { return (1.0-float32(pix)/255.0)*2.0 - 1.0 }},
        {"[-1,1] прямой (белый=1, чёрный=-1)", func(pix byte) float32 { return (float32(pix)/255.0)*2.0 - 1.0 }},
    }

    // Способы обхода двумерной матрицы для превращения в 1D тензор
    layouts := []struct {
        name string
        // функция заполняет срез data на основе gray и формулы
        fill func(dst *image.Gray, data []float32, transform func(byte) float32)
    }{
        {
            name: "Построчно (Стандартный Row-Major: Y -> X)",
            fill: func(dst *image.Gray, data []float32, transform func(byte) float32) {
                idx := 0
                for y := 0; y < 64; y++ {
                    for x := 0; x < 64; x++ {
                        data[idx] = transform(dst.GrayAt(x, y).Y)
                        idx++
                    }
                }
            },
        },
        {
            name: "По столбцам (Транспонированный Column-Major: X -> Y)",
            fill: func(dst *image.Gray, data []float32, transform func(byte) float32) {
                idx := 0
                for x := 0; x < 64; x++ {
                    for y := 0; y < 64; y++ {
                        data[idx] = transform(dst.GrayAt(x, y).Y)
                        idx++
                    }
                }
            },
        },
    }

    inputData := c.input.GetData()

    // Перебираем комбинации "Формула цвета" х "Направление осей"
    for _, layout := range layouts {
        for _, formula := range formulas {
            
            // Заполняем тензор текущей комбинацией
            layout.fill(gray, inputData, formula.fn)

            fmt.Printf("\n=== Вариант: %s + %s ===\n", layout.name, formula.name)
            fmt.Printf("Первые 5 значений тензора: %.3f %.3f %.3f %.3f %.3f\n",
                inputData[0], inputData[1], inputData[2], inputData[3], inputData[4])

            // Прогоняем модель
            if err := c.session.Run(); err != nil {
                fmt.Printf("ОШИБКА инференса: %v\n", err)
                continue
            }

            outputData := c.output.GetData()
            
            // Ищем Top-3 с исправленным min-значением
            top3 := topK(outputData, 3)
            
            fmt.Printf("РЕЗУЛЬТАТ: Победитель -> idx=%d val=%.4f", top3[0].idx, top3[0].val)
            if top3[0].idx < len(c.labels) {
                fmt.Printf(" иероглиф=%s", c.labels[top3[0].idx])
            }
            fmt.Println()

            fmt.Println("Топ-3 предсказания:")
            for i, tk := range top3 {
                if tk.idx >= 0 && tk.idx < len(c.labels) {
                    fmt.Printf("  %d: idx=%d val=%.4f char=%s\n", i+1, tk.idx, tk.val, c.labels[tk.idx])
                } else {
                    fmt.Printf("  %d: idx=%d val=%.4f (Вне словаря)\n", i+1, tk.idx, tk.val)
                }
            }
        }
    }
}

func preprocessToGray64(img image.Image) *image.Gray {
	srcBounds := img.Bounds()
	srcW, srcH := srcBounds.Dx(), srcBounds.Dy()

	dst := image.NewGray(image.Rect(0, 0, 64, 64))
	// Заливаем белым
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			dst.SetGray(x, y, color.Gray{Y: 255})
		}
	}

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
	return dst
}

type idxVal struct {
	idx int
	val float32
}

func topK(data []float32, k int) []idxVal {
    res := make([]idxVal, k)
    for i := 0; i < k; i++ {
        res[i] = idxVal{idx: -1, val: -math.MaxFloat32} // Обязательно минимальный float32
    }

    for i := 0; i < k; i++ {
        maxIdx := -1
        var maxVal float32 = -math.MaxFloat32
        for j, v := range data {
            if v > maxVal && !contains(res, j) {
                maxVal = v
                maxIdx = j
            }
        }
        if maxIdx >= 0 {
            res[i] = idxVal{maxIdx, maxVal}
        }
    }
    return res
}

func contains(res []idxVal, idx int) bool {
	for _, r := range res {
		if r.idx == idx {
			return true
		}
	}
	return false
}

// saveDebugImage уже должна быть в classifier.go, продублируем здесь
func saveDebugImage(img *image.Gray, filename string) error {
	f, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, img)
}
