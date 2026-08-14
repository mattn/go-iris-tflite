// Command train trains the iris classifier on Fisher's 150 flowers with a
// hand-written backprop/Adam loop — no TensorFlow, no C — and writes the
// result as a TensorFlow Lite flatbuffer.
//
// Features are standardized to zero mean and unit variance for training, and
// the standardization is then folded into the first layer's weights, so the
// saved model takes raw centimeter measurements. Accuracy is reported with
// stratified 5-fold cross-validation before the final model is fit on all
// 150 flowers.
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"time"

	flatbuffers "github.com/google/flatbuffers/go"

	"github.com/mattn/go-iris-tflite/iris"
)

const (
	inputs  = iris.Dim
	hidden  = 8
	classes = 3

	folds     = 5
	epochs    = 400
	batchSize = 16

	// Adam (Keras defaults)
	lr      = 0.001
	beta1   = 0.9
	beta2   = 0.999
	epsilon = 1e-7
)

// stats holds the per-feature mean and standard deviation of a training set.
type stats struct {
	mean, std [inputs]float64
}

func newStats(x [][inputs]float64) stats {
	var s stats
	for _, v := range x {
		for i, f := range v {
			s.mean[i] += f
		}
	}
	for i := range s.mean {
		s.mean[i] /= float64(len(x))
	}
	for _, v := range x {
		for i, f := range v {
			d := f - s.mean[i]
			s.std[i] += d * d
		}
	}
	for i := range s.std {
		s.std[i] = math.Sqrt(s.std[i] / float64(len(x)))
	}
	return s
}

func (s stats) apply(v [inputs]float64) []float64 {
	out := make([]float64, inputs)
	for i, f := range v {
		out[i] = (f - s.mean[i]) / s.std[i]
	}
	return out
}

// dense is a fully connected layer with Adam optimizer state.
// w is row-major [in][out].
type dense struct {
	in, out        int
	w, b           []float64
	mw, vw, mb, vb []float64
}

func newDense(in, out int, r *rand.Rand) *dense {
	d := &dense{
		in: in, out: out,
		w: make([]float64, in*out), b: make([]float64, out),
		mw: make([]float64, in*out), vw: make([]float64, in*out),
		mb: make([]float64, out), vb: make([]float64, out),
	}
	// glorot_uniform (Keras Dense default)
	limit := math.Sqrt(6.0 / float64(in+out))
	for i := range d.w {
		d.w[i] = (r.Float64()*2 - 1) * limit
	}
	return d
}

// apply performs one Adam update from accumulated gradients, using the
// Keras 3 formulation (bias corrections folded into the learning rate,
// epsilon added to the uncorrected sqrt(v)).
func (d *dense) apply(gw, gb []float64, t int) {
	alpha := lr * math.Sqrt(1-math.Pow(beta2, float64(t))) / (1 - math.Pow(beta1, float64(t)))
	adam := func(w, m, v, g []float64) {
		for i, gi := range g {
			m[i] = beta1*m[i] + (1-beta1)*gi
			v[i] = beta2*v[i] + (1-beta2)*gi*gi
			w[i] -= alpha * m[i] / (math.Sqrt(v[i]) + epsilon)
		}
	}
	adam(d.w, d.mw, d.vw, gw)
	adam(d.b, d.mb, d.vb, gb)
}

// grad holds per-batch gradient accumulators, allocated once.
type grad struct {
	w1, b1, w2, b2 []float64
}

func newGrad() *grad {
	return &grad{
		w1: make([]float64, inputs*hidden),
		b1: make([]float64, hidden),
		w2: make([]float64, hidden*classes),
		b2: make([]float64, classes),
	}
}

func (g *grad) reset() {
	clear(g.w1)
	clear(g.b1)
	clear(g.w2)
	clear(g.b2)
}

// forward computes h = tanh(x.W1 + b1) and p = softmax(h.W2 + b2).
func forward(l1, l2 *dense, x []float64, h *[hidden]float64, p *[classes]float64) {
	copy(h[:], l1.b)
	for i, v := range x {
		w := l1.w[i*hidden : (i+1)*hidden]
		for j := range h {
			h[j] += v * w[j]
		}
	}
	for j := range h {
		h[j] = math.Tanh(h[j])
	}

	copy(p[:], l2.b)
	for j := range h {
		w := l2.w[j*classes : (j+1)*classes]
		for k := range p {
			p[k] += h[j] * w[k]
		}
	}
	max := p[0]
	for _, v := range p[1:] {
		if v > max {
			max = v
		}
	}
	var sum float64
	for k := range p {
		p[k] = math.Exp(p[k] - max)
		sum += p[k]
	}
	for k := range p {
		p[k] /= sum
	}
}

// step runs forward + backward for one sample and accumulates gradients.
func step(l1, l2 *dense, x, y []float64, invN float64, g *grad) {
	var h [hidden]float64
	var p [classes]float64
	forward(l1, l2, x, &h, &p)

	// categorical crossentropy + softmax: dz2 = (p - y) / n
	var d2 [classes]float64
	for k := range d2 {
		d2[k] = (p[k] - y[k]) * invN
		g.b2[k] += d2[k]
	}

	// gw2 += h x d2, dz1 = (dz2 . W2^T) * (1 - h^2)
	var d1 [hidden]float64
	for j := range h {
		w := l2.w[j*classes : (j+1)*classes]
		gw := g.w2[j*classes : (j+1)*classes]
		var dh float64
		for k, d := range d2 {
			gw[k] += h[j] * d
			dh += w[k] * d
		}
		d1[j] = dh * (1 - h[j]*h[j])
		g.b1[j] += d1[j]
	}
	for i, v := range x {
		gw := g.w1[i*hidden : (i+1)*hidden]
		for j := range d1 {
			gw[j] += v * d1[j]
		}
	}
}

func argmax(v []float64) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// train fits a fresh model on the given standardized samples.
func train(r *rand.Rand, trX [][]float64, trY []int) (l1, l2 *dense) {
	l1 = newDense(inputs, hidden, r)
	l2 = newDense(hidden, classes, r)
	onehot := make([][]float64, len(trY))
	for i, label := range trY {
		onehot[i] = make([]float64, classes)
		onehot[i][label] = 1
	}
	idx := make([]int, len(trX))
	for i := range idx {
		idx[i] = i
	}
	g := newGrad()
	t := 0
	for epoch := 1; epoch <= epochs; epoch++ {
		r.Shuffle(len(idx), func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
		for lo := 0; lo < len(idx); lo += batchSize {
			hi := min(lo+batchSize, len(idx))
			invN := 1 / float64(hi-lo)
			g.reset()
			for _, i := range idx[lo:hi] {
				step(l1, l2, trX[i], onehot[i], invN, g)
			}
			t++
			l2.apply(g.w2, g.b2, t)
			l1.apply(g.w1, g.b1, t)
		}
	}
	return l1, l2
}

func classify(l1, l2 *dense, x []float64) (label int, prob float64) {
	var h [hidden]float64
	var p [classes]float64
	forward(l1, l2, x, &h, &p)
	label = argmax(p[:])
	return label, p[label]
}

// stratifiedFolds deals the shuffled samples of each class round-robin into
// k folds, so every fold gets 10 flowers of each species.
func stratifiedFolds(r *rand.Rand, y []int, k int) [][]int {
	fold := make([][]int, k)
	for class := 0; class < classes; class++ {
		var members []int
		for i, label := range y {
			if label == class {
				members = append(members, i)
			}
		}
		r.Shuffle(len(members), func(i, j int) { members[i], members[j] = members[j], members[i] })
		for i, m := range members {
			fold[i%k] = append(fold[i%k], m)
		}
	}
	return fold
}

// fold bakes the standardization into the first layer, so the saved model
// takes raw measurements: tanh(W((x-μ)/σ) + b) = tanh((W/σ)x + (b - Wμ/σ)).
func (s stats) fold(l1 *dense) {
	for i := 0; i < l1.in; i++ {
		w := l1.w[i*l1.out : (i+1)*l1.out]
		for j := range w {
			w[j] /= s.std[i]
			l1.b[j] -= s.mean[i] * w[j]
		}
	}
}

func main() {
	input := flag.String("data", "data/iris.csv", "iris dataset CSV")
	output := flag.String("o", "iris_model.tflite", "output model file")
	seed := flag.Int64("seed", 1, "random seed")
	flag.Parse()

	x, y, err := iris.Load(*input)
	if err != nil {
		log.Fatal(err)
	}
	count := [classes]int{}
	for _, label := range y {
		count[label]++
	}
	fmt.Printf("data: %d flowers (%s %d, %s %d, %s %d)\n", len(x),
		iris.Names[0], count[0], iris.Names[1], count[1], iris.Names[2], count[2])
	fmt.Printf("model: dense(%d->%d) tanh, dense(%d->%d) softmax, %d params\n",
		inputs, hidden, hidden, classes,
		inputs*hidden+hidden+hidden*classes+classes)

	// stratified 5-fold cross-validation, standardizing with the training
	// folds' statistics only
	started := time.Now()
	r := rand.New(rand.NewSource(*seed))
	correct := 0
	for k, testIdx := range stratifiedFolds(r, y, folds) {
		inTest := make(map[int]bool, len(testIdx))
		for _, i := range testIdx {
			inTest[i] = true
		}
		var trRaw [][inputs]float64
		var trY []int
		for i := range x {
			if !inTest[i] {
				trRaw = append(trRaw, x[i])
				trY = append(trY, y[i])
			}
		}
		s := newStats(trRaw)
		trX := make([][]float64, len(trRaw))
		for i, v := range trRaw {
			trX[i] = s.apply(v)
		}
		l1, l2 := train(r, trX, trY)
		ok := 0
		for _, i := range testIdx {
			if got, _ := classify(l1, l2, s.apply(x[i])); got == y[i] {
				ok++
			}
		}
		correct += ok
		fmt.Printf("cv fold %d/%d: %d/%d correct\n", k+1, folds, ok, len(testIdx))
	}
	fmt.Printf("stratified %d-fold: %d/%d correct (%.1f%%, %v)\n", folds,
		correct, len(x), float64(correct)*100/float64(len(x)),
		time.Since(started).Round(time.Millisecond))

	// final model on all flowers, with standardization folded into layer 1
	// so the flatbuffer takes raw centimeters
	s := newStats(x)
	trX := make([][]float64, len(x))
	for i, v := range x {
		trX[i] = s.apply(v)
	}
	started = time.Now()
	l1, l2 := train(rand.New(rand.NewSource(*seed)), trX, y)
	ok := 0
	for i := range x {
		if got, _ := classify(l1, l2, trX[i]); got == y[i] {
			ok++
		}
	}
	fmt.Printf("final training: %d/%d on its own data (%v)\n", ok, len(x),
		time.Since(started).Round(time.Millisecond))
	s.fold(l1)

	if err := os.WriteFile(*output, buildTFLite(l1, l2), 0644); err != nil {
		log.Fatal(err)
	}
	fmt.Println("wrote " + *output)
}

// TFLite flatbuffer schema constants (tensorflow/lite/schema/schema.fbs).
const (
	opFullyConnected = 9
	opSoftmax        = 25
	opTanh           = 28

	optionsFullyConnected = 8 // BuiltinOptions union member index
	optionsSoftmax        = 9
)

func floatBytes(v []float64) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(float32(x)))
	}
	return b
}

// transposed returns d.w as a TFLite fully-connected filter: [out][in] row-major.
func (d *dense) transposed() []float64 {
	t := make([]float64, len(d.w))
	for i := 0; i < d.in; i++ {
		for j := 0; j < d.out; j++ {
			t[j*d.in+i] = d.w[i*d.out+j]
		}
	}
	return t
}

func fbIntVector(b *flatbuffers.Builder, vals []int32) flatbuffers.UOffsetT {
	b.StartVector(4, len(vals), 4)
	for i := len(vals) - 1; i >= 0; i-- {
		b.PrependInt32(vals[i])
	}
	return b.EndVector(len(vals))
}

func fbOffsetVector(b *flatbuffers.Builder, offs []flatbuffers.UOffsetT) flatbuffers.UOffsetT {
	b.StartVector(4, len(offs), 4)
	for i := len(offs) - 1; i >= 0; i-- {
		b.PrependUOffsetT(offs[i])
	}
	return b.EndVector(len(offs))
}

// fbBuffer builds a Buffer table. TFLite wants tensor data 16-byte aligned.
func fbBuffer(b *flatbuffers.Builder, data []byte) flatbuffers.UOffsetT {
	var off flatbuffers.UOffsetT
	if len(data) > 0 {
		b.Prep(16, len(data))
		off = b.CreateByteVector(data)
	}
	b.StartObject(1)
	if len(data) > 0 {
		b.PrependUOffsetTSlot(0, off, 0)
	}
	return b.EndObject()
}

// fbTensor builds a float32 Tensor table.
func fbTensor(b *flatbuffers.Builder, name string, shape []int32, buffer int32) flatbuffers.UOffsetT {
	nameOff := b.CreateString(name)
	shapeOff := fbIntVector(b, shape)
	b.StartObject(4)
	b.PrependUOffsetTSlot(0, shapeOff, 0)
	// slot 1 (type) omitted: FLOAT32 = 0 is the default
	b.PrependUint32Slot(2, uint32(buffer), 0)
	b.PrependUOffsetTSlot(3, nameOff, 0)
	return b.EndObject()
}

func fbOperatorCode(b *flatbuffers.Builder, code int32) flatbuffers.UOffsetT {
	b.StartObject(4)
	b.PrependInt8Slot(0, int8(code), 0) // deprecated_builtin_code
	b.PrependInt32Slot(3, code, 0)      // builtin_code
	return b.EndObject()
}

func fbOperator(b *flatbuffers.Builder, opcodeIndex uint32, inputs, outputs []int32, optionsType byte, options flatbuffers.UOffsetT) flatbuffers.UOffsetT {
	inOff := fbIntVector(b, inputs)
	outOff := fbIntVector(b, outputs)
	b.StartObject(5)
	b.PrependUint32Slot(0, opcodeIndex, 0)
	b.PrependUOffsetTSlot(1, inOff, 0)
	b.PrependUOffsetTSlot(2, outOff, 0)
	if optionsType != 0 {
		b.PrependByteSlot(3, optionsType, 0)
		b.PrependUOffsetTSlot(4, options, 0)
	}
	return b.EndObject()
}

func buildTFLite(l1, l2 *dense) []byte {
	b := flatbuffers.NewBuilder(16 * 1024)

	buffers := []flatbuffers.UOffsetT{
		fbBuffer(b, nil), // buffer 0 is the empty sentinel
		fbBuffer(b, floatBytes(l1.transposed())),
		fbBuffer(b, floatBytes(l1.b)),
		fbBuffer(b, floatBytes(l2.transposed())),
		fbBuffer(b, floatBytes(l2.b)),
	}

	tensors := []flatbuffers.UOffsetT{
		fbTensor(b, "input", []int32{1, inputs}, 0),
		fbTensor(b, "dense/kernel", []int32{hidden, inputs}, 1),
		fbTensor(b, "dense/bias", []int32{hidden}, 2),
		fbTensor(b, "dense/BiasAdd", []int32{1, hidden}, 0),
		fbTensor(b, "tanh", []int32{1, hidden}, 0),
		fbTensor(b, "dense_1/kernel", []int32{classes, hidden}, 3),
		fbTensor(b, "dense_1/bias", []int32{classes}, 4),
		fbTensor(b, "dense_1/BiasAdd", []int32{1, classes}, 0),
		fbTensor(b, "output", []int32{1, classes}, 0),
	}

	opcodes := []flatbuffers.UOffsetT{
		fbOperatorCode(b, opFullyConnected),
		fbOperatorCode(b, opTanh),
		fbOperatorCode(b, opSoftmax),
	}

	// FullyConnectedOptions: all fields default
	b.StartObject(4)
	fcOpts1 := b.EndObject()
	b.StartObject(4)
	fcOpts2 := b.EndObject()
	// SoftmaxOptions: beta = 1.0
	b.StartObject(1)
	b.PrependFloat32Slot(0, 1.0, 0.0)
	smOpts := b.EndObject()

	operators := []flatbuffers.UOffsetT{
		fbOperator(b, 0, []int32{0, 1, 2}, []int32{3}, optionsFullyConnected, fcOpts1),
		fbOperator(b, 1, []int32{3}, []int32{4}, 0, 0),
		fbOperator(b, 0, []int32{4, 5, 6}, []int32{7}, optionsFullyConnected, fcOpts2),
		fbOperator(b, 2, []int32{7}, []int32{8}, optionsSoftmax, smOpts),
	}

	subgraphName := b.CreateString("main")
	tensorsOff := fbOffsetVector(b, tensors)
	inputsOff := fbIntVector(b, []int32{0})
	outputsOff := fbIntVector(b, []int32{8})
	operatorsOff := fbOffsetVector(b, operators)
	b.StartObject(5)
	b.PrependUOffsetTSlot(0, tensorsOff, 0)
	b.PrependUOffsetTSlot(1, inputsOff, 0)
	b.PrependUOffsetTSlot(2, outputsOff, 0)
	b.PrependUOffsetTSlot(3, operatorsOff, 0)
	b.PrependUOffsetTSlot(4, subgraphName, 0)
	subgraph := b.EndObject()

	description := b.CreateString("Iris species classifier, trained in pure Go.")
	opcodesOff := fbOffsetVector(b, opcodes)
	subgraphsOff := fbOffsetVector(b, []flatbuffers.UOffsetT{subgraph})
	buffersOff := fbOffsetVector(b, buffers)
	b.StartObject(5)
	b.PrependUint32Slot(0, 3, 0) // schema version
	b.PrependUOffsetTSlot(1, opcodesOff, 0)
	b.PrependUOffsetTSlot(2, subgraphsOff, 0)
	b.PrependUOffsetTSlot(3, description, 0)
	b.PrependUOffsetTSlot(4, buffersOff, 0)
	model := b.EndObject()

	b.FinishWithFileIdentifier(model, []byte("TFL3"))
	return b.FinishedBytes()
}
