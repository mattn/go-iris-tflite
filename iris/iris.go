// Package iris holds what the trainer and the classifier share: the four
// measurements, the three species, and the dataset loader.
package iris

import (
	"bufio"
	"fmt"
	"os"
	"strconv"
	"strings"
)

// Dim is the number of measurements per flower:
// sepal length, sepal width, petal length, petal width, all in cm.
const Dim = 4

var Features = [Dim]string{"sepal length", "sepal width", "petal length", "petal width"}

var Names = [3]string{"setosa", "versicolor", "virginica"}

// Load reads Fisher's iris dataset in the scikit-learn CSV layout: a header
// line, then one flower per line as four measurements and a class index.
func Load(path string) (x [][Dim]float64, y []int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	sc := bufio.NewScanner(f)
	line := 0
	for sc.Scan() {
		line++
		if line == 1 { // header
			continue
		}
		text := strings.TrimSpace(sc.Text())
		if text == "" {
			continue
		}
		cols := strings.Split(text, ",")
		if len(cols) != Dim+1 {
			return nil, nil, fmt.Errorf("%s:%d: want %d columns, got %d", path, line, Dim+1, len(cols))
		}
		var v [Dim]float64
		for i := 0; i < Dim; i++ {
			if v[i], err = strconv.ParseFloat(cols[i], 64); err != nil {
				return nil, nil, fmt.Errorf("%s:%d: %v", path, line, err)
			}
		}
		label, err := strconv.Atoi(cols[Dim])
		if err != nil || label < 0 || label >= len(Names) {
			return nil, nil, fmt.Errorf("%s:%d: bad class %q", path, line, cols[Dim])
		}
		x = append(x, v)
		y = append(y, label)
	}
	return x, y, sc.Err()
}
