// Command go-iris-tflite classifies iris flowers as setosa, versicolor or
// virginica from four measurements (sepal length, sepal width, petal length,
// petal width, in cm) with the trained TensorFlow Lite model.
package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"strconv"

	"github.com/mattn/go-tflite"

	"github.com/mattn/go-iris-tflite/iris"
	"github.com/mattn/go-iris-tflite/xnnpack"
)

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func main() {
	modelPath := flag.String("model", "iris_model.tflite", "path to model file")
	all := flag.Bool("all", false, "print the probability of every species, not just the winner")
	flag.Parse()
	if flag.NArg() == 0 || flag.NArg()%iris.Dim != 0 {
		fmt.Fprintf(os.Stderr, "usage: go-iris-tflite [-model iris_model.tflite] [-all] <sepal-length> <sepal-width> <petal-length> <petal-width> ...\n")
		fmt.Fprintf(os.Stderr, "measurements are in cm; give %d numbers per flower\n", iris.Dim)
		os.Exit(2)
	}
	args := flag.Args()
	flowers := make([][iris.Dim]float32, len(args)/iris.Dim)
	for i, arg := range args {
		v, err := strconv.ParseFloat(arg, 32)
		if err != nil {
			log.Fatalf("%s (%s): %v", arg, iris.Features[i%iris.Dim], err)
		}
		flowers[i/iris.Dim][i%iris.Dim] = float32(v)
	}

	model := tflite.NewModelFromFile(*modelPath)
	if model == nil {
		log.Fatal("cannot load model")
	}
	defer model.Delete()

	options := tflite.NewInterpreterOptions()
	defer options.Delete()
	if d := xnnpack.New(); d != nil {
		defer d.Delete()
		options.AddDelegate(d)
	}

	interpreter := tflite.NewInterpreter(model, options)
	if interpreter == nil {
		log.Fatal("cannot create interpreter")
	}
	defer interpreter.Delete()

	if interpreter.AllocateTensors() != tflite.OK {
		log.Fatal("cannot allocate tensors")
	}

	for _, f := range flowers {
		interpreter.GetInputTensor(0).CopyFromBuffer(&f[0])
		if interpreter.Invoke() != tflite.OK {
			log.Fatal("cannot invoke interpreter")
		}
		p := interpreter.GetOutputTensor(0).Float32s()
		label := argmax(p)
		fmt.Printf("(%g, %g, %g, %g): %s (%.1f%%)\n",
			f[0], f[1], f[2], f[3], iris.Names[label], p[label]*100)
		if *all {
			for i, name := range iris.Names {
				fmt.Printf("  %-10s %5.1f%%\n", name, p[i]*100)
			}
		}
	}
}
