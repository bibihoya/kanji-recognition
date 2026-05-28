package stroke

import (
    "fmt"
    "math"
)

// DTW вычисляет Dynamic Time Warping расстояние между двумя траекториями
func DTW(a, b []Point) float64 {
    n, m := len(a), len(b)
    if n == 0 || m == 0 {
        return math.Inf(1)
    }

    // Создаём матрицу DP
    dp := make([][]float64, n+1)
    for i := range dp {
        dp[i] = make([]float64, m+1)
        for j := range dp[i] {
            dp[i][j] = math.Inf(1)
        }
    }
    dp[0][0] = 0

    for i := 1; i <= n; i++ {
        for j := 1; j <= m; j++ {
            cost := a[i-1].DistanceTo(b[j-1])
            dp[i][j] = cost + min(
                dp[i-1][j],   // вставка
                dp[i][j-1],   // удаление
                dp[i-1][j-1], // замена
            )
        }
    }

    return dp[n][m]
}

// CompareStrokes сравнивает две черты и возвращает результат
func CompareStrokes(template, drawn Stroke, order int) StrokeResult {
    // Нормализуем обе траектории
    t := Stroke{Points: make([]Point, len(template.Points))}
    copy(t.Points, template.Points)
    d := Stroke{Points: make([]Point, len(drawn.Points))}
    copy(d.Points, drawn.Points)

    t.Normalize()
    d.Normalize()

    // DTW расстояние
    dtwScore := DTW(t.Points, d.Points)

    // Преобразуем DTW в similarity (0..1)
    // Эмпирическая формула: чем меньше расстояние, тем выше similarity
    similarity := math.Exp(-dtwScore * 3) // Коэффициент 3 подобран эмпирически

    // Сравнение углов
    tAngle := t.DirectionAngle()
    dAngle := d.DirectionAngle()
    angleDiff := math.Abs(tAngle-dAngle) * 180.0 / math.Pi
    if angleDiff > 180 {
        angleDiff = 360 - angleDiff
    }

    // Сравнение длин
    tLen := t.Length()
    dLen := d.Length()
    lengthDiff := math.Abs(tLen-dLen) / math.Max(tLen, dLen)

    // Общая оценка (взвешенная)
    angleScore := math.Exp(-angleDiff / 45.0)   // 45 градусов — уже плохо
    lengthScore := math.Exp(-lengthDiff * 3)     // разница в 30% — уже плохо
    overallScore := 0.5*similarity + 0.3*angleScore + 0.2*lengthScore

    return StrokeResult{
        Order:        order,
        DTWScore:     dtwScore,
        Similarity:   similarity,
        AngleDiff:    angleDiff,
        LengthDiff:   lengthDiff,
        OverallScore: overallScore,
    }
}

// AnalyzeKanji сравнивает все черты эталона с нарисованными пользователем
func AnalyzeKanji(template *KanjiTemplate, drawn []Stroke) AnalysisResult {
    result := AnalysisResult{
        Char:         template.Char,
        StrokeResults: make([]StrokeResult, 0, len(template.Strokes)),
        OrderCorrect:  true,
    }

    numToCompare := len(drawn)
    if numToCompare > len(template.Strokes) {
        numToCompare = len(template.Strokes)
    }

    totalScore := 0.0

    for i := 0; i < numToCompare; i++ {
        sr := CompareStrokes(template.Strokes[i], drawn[i], i+1)
        result.StrokeResults = append(result.StrokeResults, sr)
        totalScore += sr.OverallScore

        // Проверяем порядок: если пользователь нарисовал меньше черт, чем нужно
        // или черты не совпадают по порядку
    }

    // Проверка количества черт
    if len(drawn) != len(template.Strokes) {
        result.OrderCorrect = false
    }

    // Общая оценка
    if len(result.StrokeResults) > 0 {
        result.OverallScore = totalScore / float64(len(result.StrokeResults))
    }

    // Формируем обратную связь
    result.Feedback = generateFeedback(result)

    return result
}

func generateFeedback(result AnalysisResult) string {
    if result.OverallScore >= 0.9 {
        return "Отлично! Иероглиф написан практически идеально."
    } else if result.OverallScore >= 0.7 {
        return "Хорошо! Есть небольшие отклонения в траектории черт."
    } else if result.OverallScore >= 0.5 {
        return "Неплохо, но некоторые черты требуют доработки."
    } else {
        return "Требуется практика. Обратите внимание на направление и форму черт."
    }
}

// min возвращает минимум из трёх чисел
func min(a, b, c float64) float64 {
    if a <= b && a <= c {
        return a
    }
    if b <= a && b <= c {
        return b
    }
    return c
}

// PrintResults выводит результаты в читаемом виде
func PrintResults(result AnalysisResult) {
    fmt.Printf("\n=== Результаты проверки иероглифа %s ===\n", result.Char)
    fmt.Printf("Общая оценка: %.1f%%\n", result.OverallScore*100)
    fmt.Printf("Порядок черт: ")
    if result.OrderCorrect {
        fmt.Println("✓ правильный")
    } else {
        fmt.Println("✗ неправильный")
    }

    fmt.Println("\nПо чертам:")
    for _, sr := range result.StrokeResults {
        fmt.Printf("  Черта %d: схожесть %.1f%% | угол: %.1f° | длина: %.1f%% | итого: %.1f%%\n",
            sr.Order,
            sr.Similarity*100,
            sr.AngleDiff,
            sr.LengthDiff*100,
            sr.OverallScore*100,
        )
    }

    fmt.Printf("\nОбратная связь: %s\n", result.Feedback)
}