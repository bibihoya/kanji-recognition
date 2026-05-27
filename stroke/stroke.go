package stroke

import (
    "errors"
    "image"
)

// Stroke представляет одну черту иероглифа.
type Stroke struct {
    Points []image.Point // Точки, из которых состоит черта
    Order  int           // Порядковый номер черты
}

// Analyzer будет отвечать за анализ и сравнение черт.
type Analyzer struct{}

// NewAnalyzer создает новый анализатор (заглушка).
func NewAnalyzer() *Analyzer {
    return &Analyzer{}
}

// Compare сравнивает нарисованную черту с эталонной.
func (a *Analyzer) Compare(drawn Stroke, template Stroke) (float64, error) {
    // TODO: Будет реализовано позже
    return 0.0, errors.New("анализ черт еще не реализован")
}