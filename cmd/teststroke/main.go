package main

import (
    "encoding/json"
    "fmt"
    "log"
    "os"

    "kanji-recognition/stroke"
)

func main() {
    if len(os.Args) < 3 {
        fmt.Println("Использование: go run cmd/teststroke/main.go <SVG-файл> <JSON-файл с пользовательским вводом>")
        fmt.Println("  SVG-файл: эталон из KanjiVG (например, model/kanji/令.svg)")
        fmt.Println("  JSON-файл: нарисованные черты в формате [ [ [x,y], ... ], ... ]")
        os.Exit(1)
    }

    svgPath := os.Args[1]
    jsonPath := os.Args[2]

    // Загружаем эталон из KanjiVG
    fmt.Printf("Загрузка эталона из %s...\n", svgPath)
    template, err := stroke.LoadKanjiVG(svgPath, "0f9a8")
    if err != nil {
        log.Fatalf("Ошибка загрузки эталона: %v", err)
    }
    fmt.Printf("Эталон загружен: %d черт\n", len(template.Strokes))

    // Загружаем пользовательский ввод из JSON
    fmt.Printf("Загрузка пользовательского ввода из %s...\n", jsonPath)
    drawn, err := loadUserStrokes(jsonPath)
    if err != nil {
        log.Fatalf("Ошибка загрузки ввода: %v", err)
    }
    fmt.Printf("Пользовательский ввод: %d черт\n", len(drawn))

    // Сравниваем
    result := stroke.AnalyzeKanji(template, drawn)
    stroke.PrintResults(result)
}

// loadUserStrokes загружает массив черт из JSON-файла
// Формат: [ [ [x1,y1], [x2,y2], ... ], [ [x1,y1], ... ], ... ]
func loadUserStrokes(path string) ([]stroke.Stroke, error) {
    data, err := os.ReadFile(path)
    if err != nil {
        return nil, err
    }

    var rawStrokes [][][]float64
    if err := json.Unmarshal(data, &rawStrokes); err != nil {
        return nil, fmt.Errorf("некорректный JSON: %w", err)
    }

    var strokes []stroke.Stroke
    for i, rawStroke := range rawStrokes {
        var points []stroke.Point
        for _, coord := range rawStroke {
            if len(coord) >= 2 {
                points = append(points, stroke.Point{X: coord[0], Y: coord[1]})
            }
        }
        strokes = append(strokes, stroke.Stroke{
            Points: points,
            Order:  i + 1,
        })
    }

    return strokes, nil
}