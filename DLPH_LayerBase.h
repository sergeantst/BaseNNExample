#pragma once
/*
 * MEMPERBAIKI DELTA LOSS DAN GRADIEN LOSS UNTUK MULTI OUTPUT
 */
#ifndef PH_INF_LAYERBASE_H
#define PH_INF_LAYERBASE_H

#include "../Libraries/DLPH_ActModule.h"
#include "DLPH_BackupInterface.h"
#include "filesystem"
#include "future"

#define NUMBER_GATE_LSTM 4
#define NUMBER_GATE_MinimalGateUnit 2
#define Max_Learning_Rate 1.0f
constexpr float ALPHA_LEARNING_RATE = 0.001f;
constexpr float BETA1_LEARNING_RATE = 0.9f;
constexpr float BETA2_LEARNING_RATE = 0.999f;
constexpr float EPSILON = 1e-9; // Use for avoid divide by zero
constexpr float StochasticMaxMagnitude = 0.2f;

template<int Number, class A>
inline std::vector<A> ConvertArrayToVector(std::array<A, Number> Array)
{
	std::vector<A> ResultVector;
	ResultVector.resize(Number);
	for (int i = 0; i < Number; i++)
	{
		ResultVector[i] = Array[i];
	}
	return ResultVector;
}

template<int Number, class A>
inline std::array<A, Number> ConvertVectorToArray(std::vector<A> Vector)
{
	std::array<A, Number> ResultArray;
	for (int i = 0; i < Number; i++)
	{
		if (Vector.size() >= Number)
		{
			ResultArray[i] = Vector[i];
		}
	}
	return ResultArray;
}

inline bool Contains(const std::string& Data, const std::string& ElementToSearch)
{
	return Data.find(ElementToSearch) != -1;
}


//Enum untuk identifikasi proses yang sedang berlangsung di layer ini
enum PH_ProcessTypeNeuron
{
	Init, ForwardPropagation, BackwardPropagation, BackupParameter, BackupExperienceReplay, NONE_PROCESSNEURON
};

//Digunakan untuk mengubah proses neuron ke string
std::string ProcessTypeNeuronToString(PH_ProcessTypeNeuron TypeProcess);

//Enum untuk menentukan tipe gradien naik atau turun
enum  PH_GradientType
{
	GradAscent, GradDescent
};


//BASIC CLASS FROM ALL OBJECT
class  PHBase
{
protected:
	//Pointer data for access core libraries
	CorePH* CoreAccess = new CorePH;

	//Objek pointer dari PH_ActivationModule yg nantinya digunakan untuk menghitung keluaran fungsi aktivasi
	PH_ActivationModule* ActModule = new PH_ActivationModule;

	//Objek pointer dari PHLossFunction yg nantinya digunakan untuk menghitung loss/error/galat
	PHLossFunction* LossFunction = new PHLossFunction;

	//Memory and backup interface system
	MemorySystem::PHParameterMemory ParameterMemory;

	//Information about current task on this layer
	PH_ProcessTypeNeuron CurrentProcess = NONE_PROCESSNEURON;

	//Nama dari agent ini
	std::string AgentName;
};


//KELAS DASAR UNTUK SEMUA MODEL NEURON DAN LAYER
class PHBaseLayer:public PHBase
{
protected:
	PHBaseLayer();
	//Identified gradient learn model. is gradient ascent or gradient descent
	PH_GradientType GradientType = GradDescent;

	//Identified types of activation function
	PH_ActivationFunctionTypes TypesActivation = AF_Linear;

	//Identified types of loss function
	PH_LossFunctionTypes TypeLossFunction = LF_MSE;

	/**
	 * Calculate loss and get total loss with error loss gradient. Tuple 0 for total loss and tuple 1 for error gradient for backpropagation
	 * Menghitung loss dan total loss dengan gradien error nya. keluaran berupa tuple dimana index 0 merupakan total loss dan index 1 merupakan gradien error yang akan digunakan dalam backprop.
	 * @param TargetData merupakan data target atau data yang dijadikan acuan dalam proses training.
	 * @param PredictedData merupakan data keluaran atau hasil dari jaringan. data ini akan dibandingkan dengan data target untuk menentukan seberapa besar kesalahannya.
	 * @param LossType merupakan tipe loss function dari enum playhabits.
	 * @returns Keluaran berupa tuple dimana index 0 merupakan total loss dan index 1 merupakan gradien/turunan dari error.
	 */
	std::tuple<float,float> CalculateLossFunction(const PHVector& TargetData, const PHVector& PredictedData, PH_LossFunctionTypes LossType) const;

	/**
	 * Calculate derivative to activation function
	 * digunakan untuk menghitung turunan terhadap masing masing jenis fungsi aktivasi
	 * @param OutForwardProp merupakan keluaran dari network yang sudah melewati fungsi aktivasi akhir misalnya softmax.
	 * @param OutputNetwork merupakan keluaran dari network YANG BELUM MELEWATI FUNGSI AKTIVASI AKHIR. Keluaran ini masih mentah.
	 * @param ActivationType adalah tipe dari fungsi aktivasi yang digunakan.
	 */
	PHVector DerivativeOfActivationFunction(const PHVector& OutForwardProp,const PHVector& OutputNetwork,PH_ActivationFunctionTypes ActivationType) const;

	/**
	 *  Proximal Trusted Region is method for updating parameter in trusted offset region
	 *	Metode ini dasarnya membandingkan nilai parameter lama dengan yang baru/calon parameter. apabila selisih masuk dalam jarak aman maka parameter lama akan diupdate dan sebaliknya jika diluar jarak aman maka parameter baru akan diclip ke jarak aman.
	 *	@param OldValue is current parameter used, this value will be compared to new parameter
	 *	@param NewValue is next value for update, this will be compared to old value
	 *	@param Offset is how offset range new value compare to old value. Offset 0 mean same with old value and not change anything 0.3 mean 0.7-1.3 is safe region
	 *	@return New parameter value with trusted region applied
	 */
	PHMatrix2D ProximalTrustedRegionUpdate(const PHMatrix2D &OldValue,const PHMatrix2D &NewValue, float Offset = 0.35f);

	/**
	*  Proximal Trusted Region is method for updating parameter in trusted offset region
	*  Metode ini dasarnya membandingkan nilai parameter lama dengan yang baru/calon parameter. apabila selisih masuk dalam jarak aman maka parameter lama akan diupdate dan sebaliknya jika diluar jarak aman maka parameter baru akan diclip ke jarak aman.
	*	@param OldValue is current parameter used, this value will be compared to new parameter
	*	@param NewValue is next value for update, this will be compared to old value
	*	@param Offset is how offset range new value compare to old value. Offset 0 mean same with old value and not change anything 0.4 mean 0.6-1.4 is safe region
	*	@return New parameter value with trusted region applied
	*/
	PHVector ProximalTrustedRegionUpdate(const PHVector &OldValue,const PHVector &NewValue, float Offset = 0.4f);

	//Path of memory on storage
	std::string PathNameFile;
	//Name from parent block
	std::string BlockName;
	//Fill with sign of cell memory
	std::string NetworkName;

	//Layer ID for identified layer number
	int LayerID = 0;

	//Size of input from previous layer
	int InputNodes = 1;
	//Size of output to next layer
	int OutputNodes = 1;
	//Size of batch data that will be training. UKURAN INI UNTUK MENGUKUR BANYAK SET DATA YANG AKAN DITRAINING DALAM 1 STEP LEARN FUNCTION
	int BatchesSizeData=6;
	//How much step before do update to neuron. UKURAN INI MENGUKUR BERAPA LANGKAH UNTUK MELAKUKAN UPDATE PARAMETER JARINGAN.
	int StepPerUpdate = 1;
	//Count how much gradient function have been called. UKURAN INI MENGHITUNG BERAPA BANYAK FUNGSI GRADIEN DIPANGGIL.
	int CounterCallGradient = 0;
public:
	//True if current iteration ready for update parameter and false otherwise
	bool IsTimeForUpdateParameter() const { return (CounterCallGradient >= (StepPerUpdate*BatchesSizeData)) ? true : false; }

protected:
	//Variabel ini digunakan untuk menyimpan keluaran yang berasal dari fungsi aktivasi Gumbel Softmax. Middle stage ini berasal dari softmax pertama sebelum ditambah noise.
	PHVector MiddleStageGumbelSoftmax;
};












//Base class for simple feed forward layer
class PH_FFN_Layer:public PHBaseLayer
{
protected:
	//Use as input data.Vector size "I data" where I number of input features
	PHVector InputDataVector;
	//Use as weight data.Matrix size "I rows x N columns" where I number of input features and N number of output
	PHMatrix2D Weight;
	//Use as bias.Vector Size "N data" where N is number output nodes
	PHVector Bias;

	//Vector size "N data" where N is number of output nodes. This is result after through final layer activation.
	PHVector ResultForwardPropagation;
	//Vector size "N data" where N is number of output nodes.This is result before through final layer activation 
	PHVector ResultOutNetwork;

	//Save last calculate error
	float TotalLossError;
	//Get delta loss between output and activation function. Output size "N data" where N is number neuron in next layer
	PHVector DeltaLossLayer;
	//Total akumulasi dari gradien loss
	PHVector AccumulateGradientLoss;

#pragma region Adam Optimizer
	//struct which save information about momentum
	struct Momentum
	{
		PHMatrix2D WeightMomentum;
		PHVector BiasMomentum;
		void Init(int InputNodeSize, int OutputNodeSize);
	};
	Momentum momentum_;

	//struct which save information about Root Mean Square gradient
	struct RMSProp
	{
		PHMatrix2D WeightRMS;
		PHMatrix2D WeightRMS_Epsilon;

		PHVector BiasRMS;
		PHVector BiasRMS_Epsilon;

		void Init(int InputNodeSize,int OutputNodeSize);
	};
	RMSProp rms_prop_;
#pragma  endregion

	//Execute backward pass/back propagation task for update parameter
	virtual void BackwardPass(float LearningRate);
public:
	PH_FFN_Layer();

	//Get total loss error
	float GetTotalLossError() const { return TotalLossError; }

	virtual ~PH_FFN_Layer();
protected:
	/**
	 * Use for initialize memory cell data before executing any task
	 * @param ActivationType is initial identity of activation function that use by this layer.
	 * @param TypeGradient is initial type of gradient is ascent or descent mode.
	 * @param TypeLoss is initial type of loss function that use by this layer.
	 * @param PathNameFiles is location backup parameter in string path model.
	 * @param NameOfAgent is name of this agent on this project.
	 * @param BlockNames is name of the block module in the agent.
	 * @param NetworkNames is name of the network.
	 * @param LayerIDNum is identity number of this layer.
	 */
	virtual void InitialIdentity(PH_ActivationFunctionTypes ActivationType, PH_GradientType TypeGradient,PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameOfAgent, const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum);
	/**
	 * Create random parameter initialization. Data inisialisasi awal ketika tidak memiliki parameter file.
	 * @param InputFeatureSizeNode menyatakan berapa banyak input yang akan diterima oleh layer ini
	 * @param OutputSizeNode menyatakan berapa banyak keluaran dari layer ini atau berapa banyak neuron dalam layer ini
	 * @param BatchSize merupakan ukuran data set latihan yang dapat di training dalam 1 kali learn function.
	 * @param NumStepsPerUpdates merupakan setup banyak langkah yang dibutuhkan untuk melakukan update parameter layer ini.
	 */
	virtual void Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates);
	/**
	 * Download last parameter data from memory. Download data parameter dari file yang ada.
	 * @param InputFeatureSizeNode menyatakan berapa banyak input yang akan diterima oleh layer ini
	 * @param OutputSizeNode menyatakan berapa banyak keluaran dari layer ini atau berapa banyak neuron dalam layer ini
	 * @param BatchSize merupakan ukuran data set latihan yang dapat di training dalam 1 kali learn function.
	 * @param NumStepsPerUpdates merupakan setup banyak langkah yang dibutuhkan untuk melakukan update parameter layer ini.
	 */
	virtual void Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates);

	//Input data to this layer
	virtual void InputDataLayer(const PHVector& InputData);

	//Execute and calculate forward pass/ forward propagation task.Matrix size "B rows x N columns" where B is batch size and N is number of output nodes
	virtual PHVector ForwardPass();

	/**
	 * Gradient loss is function for calculate gradient error loss and do backpropagation if current step fulfill minimal batch size 
	 * @param Target is target data vector which become compare to predicted output from this layer
	 * @param LearningRate  is how fast this layer will decrease error or how fast learn to approach target data
	 * @param bIsOutputLayer Set true if this layer become last layer or output layer, false otherwise (because output layer have different method
	 */
	virtual void GradientLoss(const PHVector& Target, float LearningRate,bool bIsOutputLayer);
	//Calculating loss respect to input for backpropagation previous layer
	virtual PHVector CalculateLossRespectToInput();

public:
	//Get total trainable parameters from this layer
	int GetTotalNumberParameters() const { return (InputNodes * OutputNodes) + OutputNodes; }
	//Use for load backup data parameter to this layer
	void LoadBackupParameterData();
};











//Base class for long short term memory layer
class PH_LSTM_Layer:public PHBaseLayer
{
	//ADAM OPTIMIZER NOT IMPLEMENTED HERE
protected:
	//Vector input with I data size. I is input feature size.
	PHVector InputDataVector;
	// Vector long term data with N data,N is how much output nodes
	PHVector LongTermDataVector;
	// Vector short term data with N data,N is how much output nodes
	PHVector ShortTermDataVector;

	/*
	 * Matrix that use like weight for hidden state or short term memory. That have 4 component of weight
	 * Index 0 for forget gate,1 for input gate, 2 for output gate and 3 for candidate gate
	 *must be have "N rows x N columns"  where N number output nodes
	 */
	std::array<PHMatrix2D, NUMBER_GATE_LSTM> HiddenWeight;

	/*
	 * Matrix that use like weight for input data. That have 4 component of weight
	 * Index 0 for forget gate,1 for input gate, 2 for output gate and 3 for candidate gate
	 * Matrix weight for input must be have "I rows x N columns" where I is how much feature set and N is number of output nodes
	 */
	std::array<PHMatrix2D, NUMBER_GATE_LSTM> InputWeight;
	/*
	 * Vector that use for bias. That have 4 component of biases
	 * Index 0 for forget gate bias,1 for input gate bias, 2 for output gate bias and 3 for candidate gate bias
	 * Vector bias must be have "N data" where N is number output size
	 */
	std::array<PHVector, NUMBER_GATE_LSTM> Biases;

	//Output vector size "N data" where N is number output nodes or neuron on the next layer
	PHVector ResultInputGate;
	//Output vector size "N data" where N is number output nodes or neuron on the next layer
	PHVector ResultForgetGate;
	//Output vector size "N data" where N is number output nodes or neuron on the next layer
	PHVector ResultOutputGate;
	//Output vector size "N data" where N is number output nodes or neuron on the next layer
	PHVector ResultCandidateState;
	//Output vector size "N data" where N is number output nodes or neuron on the next layer
	PHVector ResultCellState;
	//Output vector size "N data" where N is number output nodes or neuron on the next layer
	PHVector ResultHiddenState;
	//Output vector size "N data" where N is number output nodes or neuron on the next layer
	PHVector ResultForwardPropagation;
	//Vector size "N data" where N is number of output nodes.This is result before through final layer activation 
	PHVector ResultOutNetwork;

	//Save last calculate error
	float TotalLossError;
	//Get delta loss between output and activation function. Output size "N data" where N is number neuron in next layer
	PHVector DeltaLossLayer;
	//Accumulate gradient or delta loss
	PHVector AccumulateGradientLoss;
	//Target cell state from front layer when backward pass
	PHVector BackwardCellState;
	//Adaptation learning rate
	float AdaptLearningRate;
	//Execute backward pass/back propagation task for update parameter
	virtual void BackwardPass(float LearningRate);
public:
	PH_LSTM_Layer();

	//Get total loss error
	float GetTotalLossError() const { return TotalLossError; }

	virtual ~PH_LSTM_Layer();

	//Get total trainable parameters from this layer
	int GetTotalNumberParameters() const { return 4*(InputNodes+OutputNodes+1)*OutputNodes; }

	//Use for load backup data parameter to this layer
	void LoadBackupParameterData();
protected:
	/**
	 * Use for initialize memory cell data before executing any task
	 * @param TypeActivation is initial identity of activation function that use by this layer.
	 * @param TypeGradient is initial type of gradient is ascent or descent mode.
	 * @param TypeLoss is initial type of loss function that use by this layer.
	 * @param PathNameFiles is location backup parameter in string path model.
	 * @param NameAgent is name of this agent on this project.
	 * @param BlockNames is name of the block module in the agent.
	 * @param NetworkNames is name of the network.
	 * @param LayerIDNum is identity number of this layer.
	 */
	virtual void InitialIdentity(PH_ActivationFunctionTypes TypeActivation, PH_GradientType TypeGradient,PH_LossFunctionTypes TypeLoss,const std::string& PathNameFiles, const std::string& NameAgent, const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum);
	/**
	 * Create random parameter initialization. Data inisialisasi awal ketika tidak memiliki parameter file.
	 * @param InputFeatureSizeNode menyatakan berapa banyak input yang akan diterima oleh layer ini
	 * @param OutputSizeNode menyatakan berapa banyak keluaran dari layer ini atau berapa banyak neuron dalam layer ini
	 * @param BatchSize merupakan ukuran data set latihan yang dapat di training dalam 1 kali learn function.
	 * @param NumStepsPerUpdate merupakan setup banyak langkah yang dibutuhkan untuk melakukan update parameter layer ini.
	 */
	virtual void Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize,int NumStepsPerUpdate);
	/**
	 * Download last parameter data from memory. Download data parameter dari file yang ada.
	 * @param InputFeatureSizeNode menyatakan berapa banyak input yang akan diterima oleh layer ini
	 * @param OutputSizeNode menyatakan berapa banyak keluaran dari layer ini atau berapa banyak neuron dalam layer ini
	 * @param BatchSize merupakan ukuran data set latihan yang dapat di training dalam 1 kali learn function.
	 * @param NumStepsPerUpdate merupakan setup banyak langkah yang dibutuhkan untuk melakukan update parameter layer ini.
	 */
	virtual void Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdate);

	//Getter for long term memory unit in matrix
	PHVector GetLongTermMemory() const { return LongTermDataVector; }
	//Getter for short term memory unit in matrix
	PHVector GetShortTermMemory() const { return ShortTermDataVector; }

	/**
	 * Input data to array for process. MUST BE EXECUTE THIS BEFORE RUN ANY PROPAGATION
	 * Use for input and storing data to layer. Usually use at input layer
	 * @param InputData is matrix that use for submit data training. size matrix is B rows x D columns where B is batch size and D is number input sensor/feature set
	 */
	virtual void InputDataLayer(const PHVector& InputData);
	
	/**
	* Input data to array for process. MUST BE EXECUTE THIS BEFORE RUN ANY PROPAGATION
	* Use for input and storing data to layer. Usually use between layer for communicate or transfer data
	* @param InputData is matrix that use for submit data training. size matrix is B rows x D columns where B is batch size and D is number input sensor/feature set
	* @param LongTermData is matrix that represent previous long term memory/cell state from previous layer. size matrix is B rows x H columns where B is batch size and H is number of neuron in current layer
	* @param ShortTermData is matrix that represent previous output/short term memory/hidden state from previous layer. size matrix is B rows x H columns where B is batch size and H is number of neuron in current layer
	*/
	virtual void InputDataLayer(const PHVector& InputData, const PHVector& LongTermData,const PHVector& ShortTermData);
	//Calculate forward pass through layer
	virtual PHVector ForwardPass();
	/**
	* Gradient loss is function for calculate gradient error loss and do backpropagation if current step fulfill minimal batch size
	* @param TargetData is target data vector which become compare to predicted output from this layer
	* @param TargetCellState is target cell state from next layer because backpropagation run from last layer to input layer
	* @param LearningRate  is how fast this layer will decrease error or how fast learn to approach target data
	* @param bIsOutputLayer Set true if this layer become last layer or output layer, false otherwise (because output layer have different method
	*/
	virtual void GradientLoss(const PHVector& TargetData,const PHVector& TargetCellState, float LearningRate, bool bIsOutputLayer);
private:
#pragma region Forward Propagation Function
	//Calculate forget gate or remember gate for long term memory.size "N data" where N is number output size
	PHVector CalculateForgetGate();
	//Calculate input gate for long term memory.size "N data" N is number output size
	PHVector CalculateInputGate();
	//Calculate output gate for long term memory not for output neuron. size "N data" where N is number output size
	PHVector CalculateOutputGate();
	//Calculate new candidate state for long term memory.size "N data" where N is number output size
	PHVector CalculateCandidateState();
	//Calculate current cell state or long term memory. size "N data" where N is number output size
	PHVector CalculateCurrentCellState();
	//Calculate hidden state.size "N data" where N is number output size
	PHVector CalculateCurrentHiddenState();

#pragma endregion
protected:
#pragma region Back_Propagation Function
	//Calculate derivative between loss and cell state. output size "N data" where N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToCurrentCellState()=0;
	//Calculate derivative between loss and candidate state. output size "N data" where N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToCandidateState()=0;
	//Calculate derivative between loss and output gate. output size "N data" where N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToOutputGate()=0;
	//Calculate derivative between loss and input gate. output size "N data" where N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToInputGate()=0;
	//Calculate derivative between loss and forget gate. output size "N data" where N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToForgetGate()=0;
	//Calculate derivative between loss and weight of hidden input gate. output size "N rows x N columns" where N is number output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenInput()=0;
	//Calculate derivative between loss and weight of hidden forget gate. output size "N rows x N columns" where N is number output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenForget()=0;
	//Calculate derivative between loss and weight of hidden output gate. output size "N rows x N columns" where N is number output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenOutput()=0;
	//Calculate derivative between loss and weight of candidate state. output size "N rows x N columns" where N is number output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenCandidate()=0;
	//Calculate derivative between loss and weight of data input. output size "I rows x N columns" where I is number input nodes and N is number output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightDataInput()=0;
	//Calculate derivative between loss and weight of data forget. output size "I rows x N columns" where I is number input nodes and N is number output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightDataForget()=0;
	//Calculate derivative between loss and weight of data output. output size "I rows x N columns" where I is number input nodes and N is number output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightDataOutput()=0;
	//Calculate derivative between loss and weight of data candidate. output size "I rows x N columns" where I is number input nodes and N is number output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightDataCandidate()=0;
	//calculate derivative between loss and bias for input gate. Size "N data" N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToBiasInput()=0;
	//calculate derivative between loss and bias for forget gate. Size "N data" N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToBiasForget()=0;
	//calculate derivative between loss and bias for output gate. Size "N data" N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToBiasOutput()=0;
	//calculate derivative between loss and bias for candidate state.Size "N data" N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToBiasCandidate()=0;



	//Use to calculate loss respect to previous neuron. output "I data" where I is number input nodes
	virtual PHVector CalculateLossRespectToInput()=0;
	//Use to calculate loss respect to previous hidden state/short term memory. output is "N data" where N is number output data
	virtual PHVector CalculateLossRespectToPrevHiddenState()=0;
	//Use to calculate loss respect to previous cell state/long term memory
	virtual PHVector CalculateLossRespectToPrevCellState()=0;


	//Use for tuning weight hidden
	virtual void TuneHiddenWeight(float LearningRate);
	//Use for tuning weight input
	virtual void TuneInputWeight(float LearningRate);
	//Use for tuning bias
	virtual void TuneAllBiases(float LearningRate);
#pragma endregion
};



/*
 *
 *
 *
 */



//Base class for minimal gated unit layer
class PH_MGU_Layer:public PHBaseLayer
{
#pragma region Adam Optimizer
	//struct which save information about momentum
	struct Momentum
	{
		//IxN
		std::array<PHMatrix2D,NUMBER_GATE_MinimalGateUnit> WeightInputMomentum;
		//NxN
		std::array<PHMatrix2D, NUMBER_GATE_MinimalGateUnit> WeightHiddenMomentum;
		//N data
		std::array<PHVector,NUMBER_GATE_MinimalGateUnit> BiasMomentum;
		void Init(int InputNodeSize, int OutputNodeSize);
	};
	Momentum momentum_;

	//struct which save information about Root Mean Square gradient
	struct RMSProp
	{
		//IxN
		std::array<PHMatrix2D,NUMBER_GATE_MinimalGateUnit> WeightInputRMS;
		PHMatrix2D WeightInputRMS_Epsilon;

		//NxN
		std::array<PHMatrix2D, NUMBER_GATE_MinimalGateUnit> WeightHiddenRMS;
		PHMatrix2D WeightHiddenRMS_Epsilon;

		//N data
		std::array<PHVector,NUMBER_GATE_MinimalGateUnit> BiasRMS;
		PHVector BiasRMS_Epsilon;

		void Init(int InputNodeSize, int OutputNodeSize);
	};
	RMSProp rms_prop_;
#pragma  endregion

protected:
	//Memory data from previous layer. vector size "N data" where N number of output nodes
	PHVector MemoryDataVector;
	//Use as input data.vector size "I data" where I number of input features
	PHVector InputDataVector;

	//Use as weight.Matrix size "I rows x N columns" where I number of input features and N number of output nodes
	std::array<PHMatrix2D, NUMBER_GATE_MinimalGateUnit> WeightInput;

	//Use as weight.Matrix size "N rows x N columns" where N number of output nodes
	std::array<PHMatrix2D, NUMBER_GATE_MinimalGateUnit> WeightHidden;

	//Use for bias purpose.vector size "N data" where N number of output nodes
	std::array<PHVector, NUMBER_GATE_MinimalGateUnit> Biases;

	//Vector size "N data" where N is number of output nodes
	PHVector ResultForgetGate;
	//Vector size "N data" where N is number of output nodes
	PHVector ResultCandidateState;
	//Vector size "N data" where N is number of output nodes
	PHVector ResultHiddenState;
	//Vector size "N data" where N is number of output nodes
	PHVector ResultForwardPropagation;
	//Vector size "N data" where N is number of output nodes.This is result before through final layer activation 
	PHVector ResultOutNetwork;

	//Save last calculate error
	float TotalLossError;
	//Get delta loss between output and activation function. Vector size "N data" where N is number of output nodes
	PHVector DeltaLossLayer;
	//Accumulate gradient or delta loss
	PHVector AccumulateGradientLoss;
	//Stored backward hidden state gradient
	PHVector BackwardHiddenState;
	//Adaptation learning rate
	float AdaptLearningRate;
	//Execute backward pass/back propagation task for update parameter
	virtual void BackwardPass(float LearningRate);
public:
	PH_MGU_Layer();

	//Get total loss error
	float GetTotalLossError() const { return TotalLossError; }

	virtual ~PH_MGU_Layer();

	//Get total trainable parameters from this layer
	int GetTotalNumberParameters() const { return 2*(InputNodes+OutputNodes+1)*OutputNodes; }

	//Use for load backup data parameter to this layer
	void LoadBackupParameterData();
protected:
	/**
	 * Use for initialize memory cell data before executing any task
	 * @param ActivationType is initial identity of activation function that use by this layer.
	 * @param TypeGradient is initial type of gradient is ascent or descent mode.
	 * @param TypeLoss is initial type of loss function that use by this layer.
	 * @param PathNameFiles is location backup parameter in string path model.
	 * @param NameOfAgent is name of this agent on this project.
	 * @param BlockNames is name of the block module in the agent.
	 * @param NetworkNames is name of the network.
	 * @param LayerIDNum is identity number of this layer.
	 */
	virtual void InitialIdentity(PH_ActivationFunctionTypes ActivationType, PH_GradientType TypeGradient,PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameOfAgent, const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum);
	/**
	 * Create random parameter initialization. Data inisialisasi awal ketika tidak memiliki parameter file.
	 * @param InputFeatureSizeNode menyatakan berapa banyak input yang akan diterima oleh layer ini
	 * @param OutputSizeNode menyatakan berapa banyak keluaran dari layer ini atau berapa banyak neuron dalam layer ini
	 * @param BatchSize merupakan ukuran data set latihan yang dapat di training dalam 1 kali learn function.
	 * @param NumStepsPerUpdates merupakan setup banyak langkah yang dibutuhkan untuk melakukan update parameter layer ini.
	 */
	virtual void Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates);
	/**
	 * Download last parameter data from memory. Download data parameter dari file yang ada.
	 * @param InputFeatureSizeNode menyatakan berapa banyak input yang akan diterima oleh layer ini
	 * @param OutputSizeNode menyatakan berapa banyak keluaran dari layer ini atau berapa banyak neuron dalam layer ini
	 * @param BatchSize merupakan ukuran data set latihan yang dapat di training dalam 1 kali learn function.
	 * @param NumStepsPerUpdates merupakan setup banyak langkah yang dibutuhkan untuk melakukan update parameter layer ini.
	 */
	virtual void Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates);

	//Assigning data to process. Usually use between layer for communication and transfer data
	virtual void InputDataLayer(const PHVector& InputData, const PHVector& MemoryData);
	//Assigning data to process. Usually use input data at input layer
	virtual void InputDataLayer(const PHVector& InputData);


	//Calculate forward pass through layer
	virtual PHVector ForwardPass();
	/**
	* Gradient loss is function for calculate gradient error loss and do backpropagation if current step fulfill minimal batch size
	* @param TargetData is target data vector which become compare to predicted output from this layer
	* @param LearningRate  is how fast this layer will decrease error or how fast learn to approach target data
	* @param bIsOutputLayer Set true if this layer become last layer or output layer, false otherwise (because output layer have different method
	*/
	virtual void GradientLoss(const PHVector& TargetData,const PHVector& TargetHiddenState,float LearningRate, bool bIsOutputLayer);
#pragma region Forward Propagation
	//Calculate current hidden state . size output "N data" where N is total neuron next layer
	virtual PHVector CalculateHiddenState();
	//Calculate forget gate or remember gate.size output "N data" where N is total neuron next layer
	PHVector CalculateForgetGate();
	//Calculate new candidate state . size output "N columns" where N is total neuron next layer
	PHVector CalculateCandidateState();
#pragma endregion

	//Use to calculate loss respect to previous neuron
	virtual PHVector CalculateLossRespectToInput()=0;
	//Use to calculate loss respect to previous memory
	virtual PHVector CalculateLossRespectToPrevHiddenState()=0;
	//Use to calculate loss respect to current hidden state.output size "N data" where N is number output size
	virtual PHVector CalculateLossRespectToCurrentHiddenState() = 0;
	//Calculate derivative of loss respect to candidate state. output size "N data" where N is number output size
	virtual PHVector CalculateDerivativeLossRespectToCandidateState()=0;
	//Calculate derivative of loss respect to forget gate. output size "N data" where N is number output size
	virtual PHVector CalculateDerivativeLossRespectToForgetGate()=0;

	//Calculate derivative of loss respect to weight for forget which multiply with input data. Output size "I rows x N columns" where I number of input features and N number of output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightDataForget()=0;
	//Calculate derivative of loss respect to weight for candidate which multiply with input data. Output size "I rows x N columns" where I number of input features and N number of output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightDataCandidate()=0;

	//Calculate derivative of loss respect to weight for forget which multiply with previous hidden state. Output size "N rows x N columns" where N number of output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenForget()=0;
	//Calculate derivative of loss respect to weight for candidate which multiply with previous hidden state. Output size "N rows x N columns" where N number of output nodes
	virtual PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenCandidate()=0;

	//Calculate derivative of loss respect to bias forget gate. Output size "N data" where N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToBiasForget()=0;
	//Calculate derivative of loss respect to bias candidate. Output size "N data" where N is number output nodes
	virtual PHVector CalculateDerivativeLossRespectToBiasCandidate()=0;

	//Tuning weight of hidden factor
	virtual void TuneWeightHidden(float LearningRate);
	//Tuning weight of input factor
	virtual void TuneWeightInput(float LearningRate);
	//Tuning all biases
	virtual void TuneAllBiases(float LearningRate);
};



/*
 *
 *
 *
 */
//Noise layer is special layer for adding noise to agent
class PH_NoiseLayer:public PHBase
{
	//Use as weight data.Matrix size "I rows x N columns" where I number of input features and N number of output
	PHMatrix2D Weight;
	//Use as bias.Vector Size "N data" where N is number output nodes
	PHVector Bias;

	//Vector size "N data" where N is number of output nodes. This is result after through final layer activation.
	PHVector ResultForward;

	int InputSizeNode = 1;
	int OutputSizeNode = 1;
	float MagnitudeNoise = 1.0f;
	float SmoothMagnitudeSave=1.0f;
public:
	PH_NoiseLayer(int InputSize=1, int OutputSize=1);
	PHVector Process(const PHVector& PureData, const PHVector& ManipulateData);
	void SetMagnitudeNoise(float NewMagnitude);
	/**
	 * \brief Digunakan untuk melakukan perubahan secara smooth sehingga makin lama agent makin deterministik
	 * \param TargetMagnitude Target yang dicapai setelah mencapai total iterasi sebanyak TotalStep.
	 * \param TotalStep adalah total iterasi/step untuk mencapai kondisi Magnitude = TargetMagnitude
	 */
	void SetMagnitudeNoiseChange(float TargetMagnitude, int TotalStep);
	float GetMagnitudeNoise() const { return MagnitudeNoise; }
};
#endif
