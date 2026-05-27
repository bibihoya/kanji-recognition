package classifier

import (
    "os"
    "strings"
)

func loadLabels(path string) ([]string, error) {
    data, err := os.ReadFile(path)
    if err != nil {
        return nil, err
    }
    lines := strings.Split(strings.TrimSpace(string(data)), "\n")
    // Убираем возможные пустые строки
    var clean []string
    for _, l := range lines {
        l = strings.TrimSpace(l)
        if l != "" {
            clean = append(clean, l)
        }
    }
    return clean, nil
}