package main

import (
    "fmt"
    "image"
    _ "image/jpeg"
    _ "image/png"
    "os"
)

func main() {
    if len(os.Args) < 2 {
        fmt.Println("Укажи путь к изображению")
        os.Exit(1)
    }

    path := os.Args[1]
    fmt.Println("Читаю:", path)

    file, err := os.Open(path)
    if err != nil {
        fmt.Println("ОШИБКА открытия:", err)
        os.Exit(1)
    }
    defer file.Close()

    img, format, err := image.Decode(file)
    if err != nil {
        fmt.Println("ОШИБКА декодирования:", err)
        os.Exit(1)
    }

    bounds := img.Bounds()
    fmt.Printf("Формат: %s\n", format)
    fmt.Printf("Размер: %d x %d\n", bounds.Dx(), bounds.Dy())
    fmt.Printf("Мин: (%d, %d), Макс: (%d, %d)\n", bounds.Min.X, bounds.Min.Y, bounds.Max.X, bounds.Max.Y)

    // Проверим несколько пикселей
    fmt.Println("\nЦвета пикселей (верхний левый угол):")
    for y := 0; y < 5 && y < bounds.Dy(); y++ {
        for x := 0; x < 5 && x < bounds.Dx(); x++ {
            r, g, b, a := img.At(x, y).RGBA()
            fmt.Printf("  (%d,%d): R=%d G=%d B=%d A=%d\n", x, y, r>>8, g>>8, b>>8, a>>8)
        }
    }
}