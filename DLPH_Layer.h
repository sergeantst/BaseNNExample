#pragma once

#ifndef PH_INF_LAYER_H
#define PH_INF_LAYER_H

#include "DLPH_LayerBase.h"


/*****************************************************************************************************************************************
 * ------------------------------------------------- Supervised RNN Layer Area  ---------------------------------------------------------------------
 *
 *
 *
 */

/*
 * Long Short Term Memory RNN Architecture for Supervised learning
 */
class  PH_LSTM_Supervised:public PH_LSTM_Layer
{
	/*
	 * Matrix for compare forward propagate result
	 * must be have "N data" where N is number neuron in next layer/output nodes
	 */
	PHVector TargetDataSample;
public:
	PH_LSTM_Supervised();
	~PH_LSTM_Supervised();

	/*
	 * For assign target sample data which will be compare to result from forward propagate and calculate loss between them
	 * @param TargetData is vector that represent target sample. size vector must be "N data" where N is number output nodes
	 */
	virtual void AssignTargetSampleData(PHVector TargetData);

	void GradientLoss(const PHVector& TargetData, const PHVector& TargetCellState, float LearningRate,bool bIsOutputLayer) override;

	//Use to calculate loss respect to previous neuron
	PHVector CalculateLossRespectToInput() override;
	//Use to calculate loss respect to previous hidden state/short term memory
	PHVector CalculateLossRespectToPrevHiddenState() override;
	//Use to calculate loss respect to previous cell state/long term memory
	PHVector CalculateLossRespectToPrevCellState() override;
private:


#pragma region Back_Propagation Function
	//Calculate derivative between loss and cell state. output size "N data" where N is number output size
	PHVector CalculateDerivativeLossRespectToCurrentCellState() override;
	//Calculate derivative between loss and candidate state. output size "N data" where N is number output size
	PHVector CalculateDerivativeLossRespectToCandidateState() override;
	//Calculate derivative between loss and output gate.output size "N data" where N is number output size
	PHVector CalculateDerivativeLossRespectToOutputGate() override;
	//Calculate derivative between loss and input gate. output size "N data" where N is number output size
	PHVector CalculateDerivativeLossRespectToInputGate() override;
	//Calculate derivative between loss and forget gate. output size "N data" where N is number output size
	PHVector CalculateDerivativeLossRespectToForgetGate() override;
	//Calculate derivative between loss and weight of hidden input gate. output size N rows x N columns where N is number output size
	PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenInput() override;
	//Calculate derivative between loss and weight of hidden forget gate. output size N rows x N columns where N is number output size
	PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenForget() override;
	//Calculate derivative between loss and weight of hidden output gate. output size N rows x N columns where N is number output size
	PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenOutput() override;
	//Calculate derivative between loss and weight of candidate state. output size N rows x N columns where N is number output size
	PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenCandidate() override;
	//Calculate derivative between loss and weight of data input. output size I rows x N columns where I is number input nodes and N is number output nodes
	PHMatrix2D CalculateDerivativeLossRespectToWeightDataInput() override;
	//Calculate derivative between loss and weight of data forget.  output size I rows x N columns where I is number input nodes and N is number output nodes
	PHMatrix2D CalculateDerivativeLossRespectToWeightDataForget() override;
	//Calculate derivative between loss and weight of data output. output size I rows x N columns where I is number input nodes and N is number output nodes
	PHMatrix2D CalculateDerivativeLossRespectToWeightDataOutput() override;
	//Calculate derivative between loss and weight of data candidate.  output size I rows x N columns where I is number input nodes and N is number output nodes
	PHMatrix2D CalculateDerivativeLossRespectToWeightDataCandidate() override;
	//calculate derivative between loss and bias for input gate. output size "N data" where N is number output size
	PHVector CalculateDerivativeLossRespectToBiasInput() override;
	//calculate derivative between loss and bias for forget gate. output size "N data" where N is number output size
	PHVector CalculateDerivativeLossRespectToBiasForget() override;
	//calculate derivative between loss and bias for output gate. output size "N data" where N is number output size
	PHVector CalculateDerivativeLossRespectToBiasOutput() override;
	//calculate derivative between loss and bias for candidate state.output size "N data" where N is number output size
	PHVector CalculateDerivativeLossRespectToBiasCandidate() override;
#pragma endregion


};


//-----------------------------------------------------MARGIN FOR REINFORCEMENT SECTION-------------------------------------------------------





/************************************************************************************************************************************
 *-----------------------------------------------------Q Learning Reinforcement RNN--------------------------------------------------------------
 *
 *
 *
 */

#pragma region Q Learning Value Based Reinforcement Learning Neuron
namespace ValueBasedRL {
	// Use as Q learning Deep Reinforcement Network.Contains 12 parameters Long Short Term Memory
	class  PH_Q_LSTM :public PH_LSTM_Layer
	{
	public:
		PH_Q_LSTM();
		//Setup neuron activation function types
		void SetActivationFunctionTypes(PH_ActivationFunctionTypes Types) { this->TypesActivation = Types; }
		//Use for change parameter backup path
		void SetPathParameterBackupFiles(const std::string& PathBackup);
		//Use for initialize memory cell data before executing any task
		void InitialIdentity(PH_ActivationFunctionTypes TypeActivation, PH_GradientType TypeGradient, PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameAgent, const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum) override;
		//Create random parameter initialization
		void Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates) override;
		//Download last parameter data from memory
		void Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates) override;
		//Assigning data to process. Usually use input data at input layer
		void InputDataLayer(const PHVector& InputData) override;

		PHVector ForwardPass() override;

		//Use calculate error and training this layer
		void GradientLoss(const PHVector& TargetData, const PHVector& TargetCellState, float LearningRate, bool bIsOutputLayer) override;

		//Use for paste or receive tunable parameter from another source network like weight and bias to this network.
		void ReceiveTunableParameter(const PH_Q_LSTM& SourceValueModule);
		//Use for transfer tunable parameter like weight and bias to destination module network
		void TransferTunableParameter(PH_Q_LSTM& DestValueModule);
		void SoftCopyReceive(const PH_Q_LSTM& Source, float Alpha);
		//Use for copy tunable parameter from source to this network using polyak averagin_LSTM& Source, float Alpha);
		//Use for storing parameter memory and writing it to hard file
		void StoreAndWriteParameterMemory();

		//Use for checking and clipping if weight value larger than highest clip or smaller than lowest value
		void ClippingWeightData(float LowestClip, float HighestClip);
		//Use for checking and clipping if bias value larger than highest clip or smaller than lowest value
		void ClippingBiasData(float LowestClip, float HighestClip);

		//Use to calculate loss respect to previous neuron
		PHVector CalculateLossRespectToInput() override;
		//Use to calculate loss respect to previous hidden state/short term memory
		PHVector CalculateLossRespectToPrevHiddenState() override;
		//Use to calculate loss respect to previous cell state/long term memory
		PHVector CalculateLossRespectToPrevCellState() override;
	private:
#pragma region Back_Propagation Function
		//Calculate derivative between loss and cell state. output size "N data" where N is number output size
		PHVector CalculateDerivativeLossRespectToCurrentCellState() override;
		//Calculate derivative between loss and candidate state. output size "N data" where N is number output size
		PHVector CalculateDerivativeLossRespectToCandidateState() override;
		//Calculate derivative between loss and output gate. output size "N data" where N is number output size
		PHVector CalculateDerivativeLossRespectToOutputGate() override;
		//Calculate derivative between loss and input gate. output size "N data" where N is number output size
		PHVector CalculateDerivativeLossRespectToInputGate() override;
		//Calculate derivative between loss and forget gate. output size "N data" where N is number output size
		PHVector CalculateDerivativeLossRespectToForgetGate() override;
		//Calculate derivative between loss and weight of hidden input gate. output size N rows x N columns where N is number output size
		PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenInput() override;
		//Calculate derivative between loss and weight of hidden forget gate. output size N rows x N columns where N is number output size
		PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenForget() override;
		//Calculate derivative between loss and weight of hidden output gate. output size N rows x N columns where N is number output size
		PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenOutput() override;
		//Calculate derivative between loss and weight of candidate state. output size N rows x N columns where N is number output size
		PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenCandidate() override;
		//Calculate derivative between loss and weight of data input. output size I rows x N columns where I is number input nodes and N is number output nodes
		PHMatrix2D CalculateDerivativeLossRespectToWeightDataInput() override;
		//Calculate derivative between loss and weight of data forget.  output size I rows x N columns where I is number input nodes and N is number output nodes
		PHMatrix2D CalculateDerivativeLossRespectToWeightDataForget() override;
		//Calculate derivative between loss and weight of data output. output size I rows x N columns where I is number input nodes and N is number output nodes
		PHMatrix2D CalculateDerivativeLossRespectToWeightDataOutput() override;
		//Calculate derivative between loss and weight of data candidate.  output size I rows x N columns where I is number input nodes and N is number output nodes
		PHMatrix2D CalculateDerivativeLossRespectToWeightDataCandidate() override;
		//calculate derivative between loss and bias for input gate.output size "N data" where N is number output size
		PHVector CalculateDerivativeLossRespectToBiasInput() override;
		//calculate derivative between loss and bias for forget gate. output size "N data" where N is number output size
		PHVector CalculateDerivativeLossRespectToBiasForget() override;
		//calculate derivative between loss and bias for output gate. output size "N data" where N is number output size
		PHVector CalculateDerivativeLossRespectToBiasOutput() override;
		//calculate derivative between loss and bias for candidate state.output size "N data" where N is number output size
		PHVector CalculateDerivativeLossRespectToBiasCandidate() override;
#pragma endregion

	};


	//Use as Deep Reinforcement Learning NN. Minimal Gate Unit is architecture from this module. Contains 6 parameters
	class  PH_Q_MGU :public PH_MGU_Layer
	{
	public:
		PH_Q_MGU();
		//Setup neuron activation function types
		void SetActivationFunctionTypes(PH_ActivationFunctionTypes Types) { this->TypesActivation = Types; }
		//Use for change parameter backup path
		void SetPathParameterBackupFiles(const std::string& PathBackup);
		//Use for initialize memory cell data before executing any task
		void InitialIdentity(PH_ActivationFunctionTypes ActivationType, PH_GradientType TypeGradient, PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameOfAgent, const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum) override;
		//Create random parameter initialization
		void Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates) override;
		//Download last parameter data from memory
		void Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates) override;

		//Assigning data to process. Usually use between layer for communication and transfer data
		void InputDataLayer(const PHVector& InputData, const PHVector& MemoryData) override;
		//Assigning data to process. Usually use input data at input layer
		void InputDataLayer(const PHVector& InputData) override;


		//Calculate forward pass through layer
		PHVector ForwardPass() override;
		//Execute backward pass/ back propagation task. Target come from next layer neuron back propagation result, DeltaLoss calculate by loss function 
		void GradientLoss(const PHVector& TargetData, const PHVector& TargetHiddenState, float LearningRate, bool bIsOutputLayer) override;


		//Use for storing parameter memory and writing it to hard file
		void StoreAndWriteParameterMemory();

		//Use for paste or receive tunable parameter from another source network like weight and bias to this network.
		void ReceiveTunableParameter(const PH_Q_MGU& SourceValueModule);
		//Use for transfer tunable parameter like weight and bias to destination module network
		void TransferTunableParameter(PH_Q_MGU& DestValueModule);
		//Use for copy tunable parameter from source to this network using polyak averaging 
		void SoftCopyReceive(const PH_Q_MGU& Source, float Alpha);

		//Use for checking and clipping if weight value larger than highest clip or smaller than lowest value
		void ClippingWeightData(float LowestClip, float HighestClip);
		//Use for checking and clipping if bias value larger than highest clip or smaller than lowest value
		void ClippingBiasData(float LowestClip, float HighestClip);

		//Calculating hidden state
		PHVector CalculateHiddenState() override;
		//Use to calculate loss respect to previous neuron
		PHVector CalculateLossRespectToInput() override;
		//Use to calculate loss respect to previous memory
		PHVector CalculateLossRespectToPrevHiddenState() override;
	protected:
		PHVector CalculateLossRespectToCurrentHiddenState() override;
		//Calculate derivative of loss respect to candidate state. Output size "N data" where N is number neuron in next layer
		PHVector CalculateDerivativeLossRespectToCandidateState() override;
		//Calculate derivative of loss respect to forget gate. Output size "N data" where N is number neuron in next layer
		PHVector CalculateDerivativeLossRespectToForgetGate() override;

		//Calculate derivative of loss respect to weight for forget which multiply with input data. Output size "I rows x N columns" where I number of input features and N number of output nodes
		PHMatrix2D CalculateDerivativeLossRespectToWeightDataForget() override;
		//Calculate derivative of loss respect to weight for candidate which multiply with input data. Output size "I rows x N columns" where I number of input features and N number of output nodes
		PHMatrix2D CalculateDerivativeLossRespectToWeightDataCandidate() override;

		//Calculate derivative of loss respect to weight for forget which multiply with previous hidden state. Output size "N rows x N columns" where N number of output nodes
		PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenForget() override;
		//Calculate derivative of loss respect to weight for candidate which multiply with previous hidden state. Output size "N rows x N columns" where N number of output nodes
		PHMatrix2D CalculateDerivativeLossRespectToWeightHiddenCandidate() override;

		//Calculate derivative of loss respect to bias forget gate. Output size "N data" where N is number output nodes
		PHVector CalculateDerivativeLossRespectToBiasForget() override;
		//Calculate derivative of loss respect to bias candidate. Output size "N data" where N is number output nodes
		PHVector CalculateDerivativeLossRespectToBiasCandidate() override;
	};


	//Q network with DNN neuron type. Contain 2 parameters only
	class  PH_QDNN :public PH_FFN_Layer
	{
		//Adaptation learning rate
		float AdaptLearningRate;

	public:
		PH_QDNN();
		//Setup neuron to use activation function or not
		void SetTypeActivationFunction(PH_ActivationFunctionTypes Type) { this->TypesActivation = Type; }
		//Use for change parameter backup path
		void SetPathParameterBackupFiles(const std::string& PathBackup);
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
		void InitialIdentity(PH_ActivationFunctionTypes ActivationType, PH_GradientType TypeGradient, PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameOfAgent, const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum) override;
		//Create random parameter initialization
		void Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates) override;
		//Download last parameter data from memory
		void Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates) override;
		//Stored data to layer
		void InputDataLayer(const PHVector& InputData) override;
		//Calculate forward pass through this layer
		PHVector ForwardPass() override;

		//Execute backward pass/back propagation task. DeltaLossResOut come from next layer neuron back propagation result, DeltaLossResOut mean Target value if use with activation function 
		void GradientLoss(const PHVector &Target, float AdaptationLearningRate,bool bIsOutputLayer);
		//Use for storing parameter memory and writing it to hard file
		void StoreAndWriteParameterMemory();

		//Use for paste or receive tunable parameter from another source network like weight and bias to this network.
		void ReceiveTunableParameter(const PH_QDNN& SourceValueModule);
		//Use for transfer tunable parameter like weight and bias to destination module network
		void TransferTunableParameter(PH_QDNN& DestValueModule);
		//Use for copy tunable parameter from source to this network using polyak averaging 
		void SoftCopyReceive(const PH_QDNN& Source, float Alpha);

		//Calculating loss respect to input for backpropagation previous layer
		PHVector CalculateLossRespectToInput() override;

		//Use for checking and clipping if weight value larger than highest clip or smaller than lowest value
		void ClippingWeightData(float LowestClip, float HighestClip);
		//Use for checking and clipping if bias value larger than highest clip or smaller than lowest value
		void ClippingBiasData(float LowestClip, float HighestClip);
	};
}
#pragma endregion






#pragma region Advanced Development Value Based RL


/*
 * ------------------------------------------------------------------------CATEGORICAL USAGE----------------------------------------------------------
 */

//Dueling Recurrent Q Network system. This class also contain Q aggregator for finalizing result Dueling RQN. Categorical Usage.
class  PH_DuelingRQN :public PHBase
{
	//For receive state input and process it
	PHVector InputStates;
	//Name of this network
	static std::string BlockName;

	//Module which result action Q value or action advantages
	std::vector<ValueBasedRL::PH_Q_MGU> ActionPredictorModule;

	//Module which result value of state
	std::vector<ValueBasedRL::PH_QDNN> ValueStateModule;


	//Last consequence that received by this network
	float LastConsequence;
	//Output size
	int OutputSize;
	//Total number of layer
	int DenseLayerNum=12;

	//Weight clipping number
	float WeightClipping = 2.0f;
	//Bias clipping number
	float BiasClipping = 10.0f;
protected:
	//Do forward propagation before calculating Q value
	void ForwardPropagation();
	//Check whether parameter memory is exist or not. Input with path of file/name of file if at same directory
	bool CheckParameterMemory(const std::string &NameFile,const std::string &AgentNameCheck,const std::string &BlockNamesCheck);
public:
	//Default constructor
	PH_DuelingRQN(int DenseLayersNumber=12);
	//Initialize Dueling RQN network with deploy data from file or make distribution parameter if file not exist
	void Init(int FeatureInputSizeNode, int OutputSizeNode,int BatchSize,int StepForUpdate, const std::string &PathFiles, const std::string NameOfAgent,const std::string NameOfBlock);

	//Calculate Q value after do forward propagation
	PHVector GenerateQ_Forward();
	
	/*Do backward propagation and parameter update and also write parameter to memory before updated to file on disk
	 * TemporalDifferenceError is same with target value on supervised learning but use additional parameter consequence minus output predicted network
	 */
	void BackwardPass(const float TemporalDifferenceError,const float AdaptationLearningRate,const float Consequence);
	//Update state input before calculate Q value
	void UpdateStates(const PHVector& NewState);

	//Use for change parameter backup path
	void SetPathParameterBackupFiles(const std::string& PathBackup);
	//Use for paste or receive tunable parameter from another network like weight and bias to this network.
	void ReceiveTunableParameter(const PH_DuelingRQN& SourceNetwork);
	//Use for transfer tunable parameter like weight and bias to destination action module network
	void TransferTunableParameter(PH_DuelingRQN& DestinationNetwork);
	//Use for copy tunable parameter from source to this network using polyak averaging 
	void SoftCopyReceive(const PH_DuelingRQN& Source, float Alpha);
	//Command for storing parameter data and write it to memory storage
	void StoreAndWriteParameterMemory();
	//Command for load and read parameter data memory from file on storage. CAN'T USE FOR INITIALIZATION SO EXECUTE THIS AFTER INIT
	void LoadBackupParameterDataMemory();
	//Use for reset variable that use for reinforcement learning like Reward etc
	void ResetReinforcementLearningParameter() { this->LastConsequence = 0; };
	//Use for setup clipping parameter data
	void SetClippingParameter(float WeightClip, float BiasClip);
	//Get total loss error Dueling RQN
	float GetTotalLossError() const;
	//Get total setup dense layer
	int GetTotalDenseLayerNum() const { return DenseLayerNum; }
	//Get total trainable parameters from this module
	int GetTotalNumberParameters() const;
};



//Class specified for a few critic network with identical structures
class  PH_Critic3Pairing
{
	//First critic network
	PH_DuelingRQN FirstCriticNetwork;
	//Second critic network
	PH_DuelingRQN SecondCriticNetwork;
	//Third critic network
	PH_DuelingRQN ThirdCriticNetwork;

public:
	PH_Critic3Pairing(int NumDenseCritic = 10);
	/**
	 * Initialize this pairing critic network.
	 * @param InputNodeSize is how big or how much feature can be pass in to the network.
	 * @param OutputNodeSize is how much output node pass out from network.
	 * @param BatchSize is size of batch data set.
	 * @param StepForUpdate is how much iteration step before update parameter
	 * @param PathBackupFile is string mode of path backup parameter files.eg "D:/DATA"
	 * @param NameOfAgent is name of this agent project.eg "SERELYNE"
	 * @param BlockName is name of module block in the network.
	 */
	void Init(int InputNodeSize, int OutputNodeSize, int BatchSize, int StepForUpdate, const std::string& PathBackupFile, const std::string& NameOfAgent, const std::string& BlockName);

	//Update current state with new state
	void InputDataToModule(const PHVector& NewData);

	//Forward passing and generate Q value
	std::tuple<PHVector, PHVector, PHVector> GenerateQ_Forward();

	/**
	 * Backward passing
	 * @param TemporalDifferenceError is TD target minus current Q value.
	 * @param AdaptationLearningRate is learning rate with adaptation model so can be slow or fast depend on learning situation.
	 * @param Consequence is reward or punishment that give for learning.
	 */
	void BackwardPass(const float TemporalDifferenceError, float AdaptationLearningRate, const float Consequence);
	//Use for change parameter backup path
	void SetPathParameterBackupFiles(const std::string& PathBackup);
	//Use for paste or receive tunable parameter from another network like weight and bias to this network.
	void ReceiveTunableParameter(const PH_Critic3Pairing& SourceNetwork);
	//Use for paste or receive tunable parameter from another network like weight and bias to this network.
	void ReceiveTunableParameter(const PH_DuelingRQN& SourceNet);
	//Use for transfer tunable parameter like weight and bias to destination action module network
	void TransferTunableParameter(PH_Critic3Pairing& DestinationNetwork);
	//Use for copy tunable parameter from source to this network using polyak averaging 
	void SoftCopyReceive(const PH_Critic3Pairing& Source, float Alpha);
	//Use for copy tunable parameter from source to this network using polyak averaging 
	void SoftCopyReceive(const PH_DuelingRQN& Source, float Alpha);
	//Command for storing parameter data and write it to memory storage
	void StoreAndWriteParameterMemory();
	//Command for load and read parameter data memory from file on storage. CAN'T USE FOR INITIALIZATION SO EXECUTE THIS AFTER INIT
	void LoadBackupParameterDataMemory();
	//Compares between critics network for get minimum Q value based on action
	std::tuple<PH_DuelingRQN, float> GetMinimumQ_Function(int IndexAction);
	//Total loss error from first critic network
	float GetLossFirstCritic() const { return FirstCriticNetwork.GetTotalLossError(); }
	//Total loss error from second critic network
	float GetLossSecondCritic() const { return SecondCriticNetwork.GetTotalLossError(); }
	//Total loss error from third critic network
	float GetLossThirdCritic() const { return ThirdCriticNetwork.GetTotalLossError(); }
	//Get layer dense or how much layer in critic module
	int GetNumDenseLayerCritic() const { return FirstCriticNetwork.GetTotalDenseLayerNum(); }
	//Get total trainable parameters from this layer
	int GetTotalNumberParameters() const { return (3 * FirstCriticNetwork.GetTotalNumberParameters()); }
};


/**
 * \brief MiniRainbow DQN merupakan versi downgrade dari rainbow DQN
 * dimana Rainbow DQN menggunakan 7 peningkatan yaitu Double Q learning,Dueling Network,Prioritized Experience Replay
 * MultiStep Learning,Distributional RL,Noisy Net dan Integrated Method
 * sedangkan untuk versi mini menggunakan 4 peningkatan yaitu Double Q Learning,Dueling Network,Prioritized Experience Replay dan Noisy Net
 */
class PH_MiniRainbowDQN: public PHBase
{
	PHMemoryReplayExperience MemoryReplayBuffer;
	//Main module network
	PH_DuelingRQN MainModule;
	//Target module network for training
	PH_Critic3Pairing TargetModule;
	//Use as noise layer
	PH_NoiseLayer LastNoiseLayer;



	//For receive state input and process it
	PHVector InputStates;
	//Save result from Actor Network/Policy vector
	PHVector ResultForwardPassAction;
	//Save result from Main Critic Network. This Result will be fill during forward pass
	float ResultQ_Value;
	//Save result from Target Critic Network. This Result will be fill during backward pass
	float ResultQ_Target;

	//Search the minimum Q value between combination
	std::tuple<PHMatrix2D, PHMatrix2D> SearchMinimum_Q_Value(std::tuple<PHMatrix2D, PHMatrix2D, PHMatrix2D> FirstTuple, std::tuple<PHMatrix2D, PHMatrix2D, PHMatrix2D> SecondTuple) const;

	//Check whether file memory is exist or not. Input with path of file/name of file if at same directory
	bool CheckAvailableMemory(const std::string& PathOfFile, const std::string& AgentNameCheck) const;

	//Use for identify agent name 
	std::string AgentNames;
	//Path file for experience file
	std::string PathExperienceFiles;

	//How many step or iteration which execute using stochastic policy
	int TotalStochasticStep = 1;
	//Save information about last learning rate
	float LastAdaptiveLearningRate;
	//Set decay or discount factor for expected Q in the future
	float Decay;
	//Last reward that received by this network
	float LastReward;
	//How much total consequence collected from agent during training
	float AccumulatedConsequence;
	//How much iteration before backup parameter to memory file
	int BackupIteration;
	//Use for identified how much iterate before copy weight to target network
	int IterationCopyWeightEvery;
	//How many iteration happened until this time
	int TotalIteration = 0;
	//Save about current take/decision action index
	int TakeActionIndex;
	//Save last TD error for debugging purpose
	float LastTemporalDifferenceError = 0.0f;

	//Weight clipping number
	float WeightClipping = 2.0f;
	//Bias clipping number
	float BiasClipping = 10.0f;

	std::chrono::duration<float> BackupParameterDataTime;


	int NumDenseMainModule = 24;
	int BatchSizeData = 8;
protected:
	/**
	* Do learning through backward pass only in 1 times.
	* Backward pass berbeda dengan Learn karena backward pass hanya dilakukan 1 kali untuk setiap 1 kali forward pass dan hanya untuk 1 data saja
	* @param NextState is next of the current state or result from action which applied to the current state.
	* @param Consequence is result from action which applied to the current state in the form reward or punishment.
	 */
	void BackwardPass(const PHVector& NextState, float Consequence,float WeightPrioritized);
	//Calculate forward pass where decision come and make by actor network. This output as action index
	void ForwardPass(const PHVector& NewState);
	//Calculate TD error by given state and consequence
	float CalculateTemporalDifferenceError(const PHVector& CurrentState, const PHVector& NextState, float Consequence);
public:
	PH_MiniRainbowDQN(int NumDenseLayer=24,int BatchSize=8);

	/**
	* Initialize SAC network model
	* @param FeatureInputSizeNode is how big or how much feature can be pass in to the network.
	* @param OutputSizeNode is how much output node pass out from network.
	* @param StepForUpdate is how much iteration step before update parameter.
	* @param DecayNum is decay number for Temporal Difference Formula.
	* @param IterationCopyWeight is soft copy parameter number or polyak averaging system. Calculate and get alpha.
	* @param BackupIterationNum is how much iteration for do backup parameter or make save check point.
	* @param PathParameterMem is string mode of path backup parameter files.eg "D:/DATA"
	* @param PathExperienceMem is string mode of path experience replay buffer memory files.
	* @param NameOfAgent is name of this agent project. eg "SERELYNE"
	*/
	void Init(int FeatureInputSizeNode, int OutputSizeNode, int StepForUpdate, float DecayNum, int IterationCopyWeight, int BackupIterationNum, const std::string& PathParameterMem, const std::string& PathExperienceMem, const std::string& NameOfAgent);

	//Use for set how much iteration before doing backup parameter
	void SetBackupIterationParameter(int BackupIterationNum);

	//Use for set how much iteration for soft copy average
	void SetPolyakIterationCopy(int IterationCopyEvery);

	//Do forward pass and get action index that choose by agent.
	int Predict(const PHVector& NewState);

	/**
	 * \brief Learn merupakan proses training yang menjalankan forward pass dan backward pass dalam beberapa kali untuk banyak data, yaitu seukuran batch size
	 * \param NextState merupakan next state hasil dari aksi yang diterapkan ke lingkungan
	 * \param Consequence merupakan hukuman atau hadiah yang diterima agent
	 */
	void Learn(const PHVector& NextState, float Consequence);
	/**
	 * Use for change parameter backup path
	 * @param PathBackup is path string mode of backup parameter file will be generate or download.
	 */
	void SetPathParameterBackupFiles(const std::string& PathBackup);
	/**
	 * Use for change parameter backup path
	 * @param PathBackup is path string mode of backup parameter file will be generate or download.
	 */
	void SetPathExperienceReplayFiles(const std::string& PathBackup);
	/**
	 * Use for paste or receive tunable parameter from another network like weight and bias to this network.
	 * @param SourceNetwork is source of parameter data network which will be copy and paste to this network.
	 */
	void ReceiveTunableParameter(const PH_MiniRainbowDQN& SourceNetwork);

	/**
	 * Use for transfer tunable parameter like weight and bias to destination action module network
	 * @param DestinationNetwork is destination of copy parameter data. so parameter data from this network will be copy and paste to destination network.
	 */
	void TransferTunableParameter(PH_MiniRainbowDQN& DestinationNetwork);

	/**
	 * Use for copy tunable parameter from source to this network using polyak averaging
	 * @param Source is source parameter data network which parameter will be copy and paste it smoothly to this network
	 * @param Alpha is how large or small data will be transfer or copy
	 */
	void SoftCopyReceive(const PH_MiniRainbowDQN& Source, float Alpha);
	//Command for storing parameter data and write it to memory storage
	void StoreAndWriteParameterMemory();
	//Command for load and read parameter data and replay buffer memory from file on storage. CAN'T USE FOR INITIALIZATION SO EXECUTE THIS AFTER INIT
	void LoadBackupDataMemory();
	//Use for reset variable that use for reinforcement learning like Reward etc
	void ResetReinforcementLearningParameter();
	//Use for setup clipping parameter data
	void SetClippingParameter(float WeightClip, float BiasClip);
	//Set stochastic agent
	void SetAsStochastic(bool bIsStochastic, int ForHowManyIteration);
	//Getter for current process neuron
	PH_ProcessTypeNeuron GetCurrentProcessNeuron() const { return CurrentProcess; }
	//Getter for current process neuron in string form
	std::string GetCurrentProcessNeuronStr() const { return ProcessTypeNeuronToString(CurrentProcess); }
	//Getter total iteration
	int GetTotalIteration() const { return TotalIteration; }
	//Set the name of this agent
	void SetAgentName(const std::string& NewAgentName) { this->AgentNames = NewAgentName; }

	//Get total loss from main network
	float GetLossMainNetwork() const;
	//Get total mean loss from Target net
	float GetMeanLossTargetNet() const;
	//Get total trainable parameters from this layer
	int GetTotalNumberParameters() const;
	//Get noise magnitude
	float GetNoiseLayerMagnitude() const { return LastNoiseLayer.GetMagnitudeNoise(); }
	//Get last TD error
	float GetLastTemporalDifferenceError() const { return LastTemporalDifferenceError; }
};
#pragma endregion











/************************************************************************************************************************************
 *-----------------------------------------------------Policy Gradient Reinforcement RNN--------------------------------------------------------------
 *
 *
 *
 */

#pragma region Policy Gradient Network Policy Based Reinforcement Learning Neuron

namespace PolicyGradientRL {

	//Policy gradient DNN neuron
	class  PH_PGDNN :public PH_FFN_Layer
	{
		//Adaptation learning rate
		float AdaptLearningRate;

	public:
		PH_PGDNN();
		//Setup neuron to use activation function or not
		void SetTypeActivationFunction(PH_ActivationFunctionTypes Type) { this->TypesActivation = Type; }
		//Use for change parameter backup path
		void SetPathParameterBackupFiles(const std::string& PathBackup);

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
		void InitialIdentity(PH_ActivationFunctionTypes ActivationType, PH_GradientType TypeGradient, PH_LossFunctionTypes TypeLoss, const std::string& PathNameFiles, const std::string& NameOfAgent, const std::string& BlockNames, const std::string& NetworkNames, const int LayerIDNum) override;
		//Create random parameter initialization
		void Init_DataDistribution(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates) override;
		//Download last parameter data from memory
		void Init_DownloadParameterData(int InputFeatureSizeNode, int OutputSizeNode,int BatchSize, int NumStepsPerUpdates) override;

		//Input data to this layer
		void InputDataLayer(const PHVector& InputData) override;

		//Execute and calculate forward pass/ forward propagation task.Matrix size "B rows x N columns" where B is batch size and N is number of output nodes
		PHVector ForwardPass() override;

		//Execute backward pass/back propagation task. Target is result from another network for learning
		void GradientLoss(const PHVector& Target, float AdaptationLearningRate,bool bIsOutputLayer) override;
		//Use for storing parameter memory and writing it to hard file
		void StoreAndWriteParameterMemory();

		//Use for paste or receive tunable parameter from another source network like weight and bias to this network.
		void ReceiveTunableParameter(const PH_PGDNN& SourceValueModule);
		//Use for transfer tunable parameter like weight and bias to destination module network
		void TransferTunableParameter(PH_PGDNN& DestValueModule);
		//Use for copy tunable parameter from source to this network using polyak averaging 
		void SoftCopyReceive(const PH_PGDNN& Source, float Alpha);

		//Calculating loss respect to input for backpropagation previous layer
		PHVector CalculateLossRespectToInput() override;

		//Use for checking and clipping if weight value larger than highest clip or smaller than lowest value
		void ClippingWeightData(float LowestClip, float HighestClip);
		//Use for checking and clipping if bias value larger than highest clip or smaller than lowest value
		void ClippingBiasData(float LowestClip, float HighestClip);
	};
}








/*
 *---------------------------------------------- HYBRID BASED (VALUE-POLICY)----------------------------------------------
 *
 */

#pragma region Hybrid Based Reinforcement Learning
//MASIH DALAM TAHAP PENELITIAN
//Advanced Soft Actor Critic with critic Dueling RQN Network and Actor use Clipping Technique.
class  PH_Cate_AdvancedSAC:public PHBase
{
	PHMemoryReplayExperience MemoryReplayBuffer;

	//Actor network module
	std::vector<PolicyGradientRL::PH_PGDNN> ActorModule;

	//This is main network for critic
	PH_Critic3Pairing MainCriticNet;
	//This is target critic network
	PH_Critic3Pairing TargetCriticNet;

	//For receive state input and process it
	PHVector InputStates;

	//Save result from Actor Network/Policy vector
	PHVector ResultForwardPassAction;
	//Save result from Main Critic Network. This Result will be fill during forward pass
	float ResultQ_Value;
	//Save result from Target Critic Network. This Result will be fill during backward pass
	float ResultQ_Target;

	//Search the minimum Q value between combination
	std::tuple<PHMatrix2D,PHMatrix2D> SearchMinimum_Q_Value(std::tuple<PHMatrix2D, PHMatrix2D, PHMatrix2D> FirstTuple, std::tuple<PHMatrix2D, PHMatrix2D, PHMatrix2D> SecondTuple);

	//Check whether file memory is exist or not. Input with path of file/name of file if at same directory
	bool CheckAvailableMemory(const std::string& PathOfFile, const std::string &AgentNameCheck) const;

	//Use for identify agent name 
	static std::string AgentNames;
	//Path file for experience file
	static std::string PathExperienceFiles;

	//Save information about last learning rate
	float LastAdaptiveLearningRate;
	//Current entropy temperature
	float EntropyTemperatureAlpha;
	//Set decay or discount factor for expected Q in the future
	float Decay;
	//Last reward that received by this network
	float LastReward;
	//How much total consequence collected from agent during training
	float AccumulatedConsequence;
	//How much iteration before backup parameter to memory file
	int BackupIteration;
	//Use for identified how much iterate before copy weight to target network
	int IterationCopyWeightEvery;
	//How many iteration happened until this time
	int TotalIteration = 0;
	//Save about current take/decision action index
	int TakeActionIndex;

	//Weight clipping number
	float WeightClipping = 2.0f;
	//Bias clipping number
	float BiasClipping = 10.0f;

	std::chrono::duration<float> BackupParameterDataTime;

	//JUMLAH DENSE LAYER UNTUK ACTOR POLICY
	int DenseActorNet = 40;
	int BatchSizeData = 8;

protected:
	/**
	* Do learning through backward pass only in 1 times.
	* Backward pass berbeda dengan Learn karena backward pass hanya dilakukan 1 kali untuk setiap 1 kali forward pass dan hanya untuk 1 data saja
	* @param NextState is next of the current state or result from action which applied to the current state.
	* @param Consequence is result from action which applied to the current state in the form reward or punishment.
	 */
	void BackwardPass(const PHVector& NextState, float Consequence);
	//Calculate forward pass where decision come and make by actor network. This output as action index
	void ForwardPass(const PHVector& NewState);
public:
	PH_Cate_AdvancedSAC(int NumDenseActor=40,int NumDenseCritic=24,int BatchSize=8);
	/**
	* Initialize SAC network model
	* @param FeatureInputSizeNode is how big or how much feature can be pass in to the network.
	* @param OutputSizeNode is how much output node pass out from network.
	* @param StepForUpdate is how much iteration step before update parameter.
	* @param DecayNum is decay number for Temporal Difference Formula.
	* @param IterationCopyWeight is soft copy parameter number or polyak averaging system. Calculate and get alpha.
	* @param BackupIterationNum is how much iteration for do backup parameter or make save check point.
	* @param PathParameterMem is string mode of path backup parameter files.eg "D:/DATA"
	* @param PathExperienceMem is string mode of path experience replay buffer memory files.
	* @param NameOfAgent is name of this agent project. eg "SERELYNE"
	*/
	void Init(int FeatureInputSizeNode, int OutputSizeNode,int StepForUpdate, float DecayNum, int IterationCopyWeight, int BackupIterationNum, const std::string& PathParameterMem,const std::string& PathExperienceMem, const std::string &NameOfAgent);

	//Use for set how much iteration before doing backup parameter
	void SetBackupIterationParameter(int BackupIterationNum);

	//Use for set how much iteration for soft copy average
	void SetPolyakIterationCopy(int IterationCopyEvery);

	//Do forward pass and get action index that choose by agent.
	int Predict(const PHVector& NewState);

	/**
	 * \brief Learn merupakan proses training yang menjalankan forward pass dan backward pass dalam beberapa kali untuk banyak data, yaitu seukuran batch size
	 * \param NextState merupakan next state hasil dari aksi yang diterapkan ke lingkungan
	 * \param Consequence merupakan hukuman atau hadiah yang diterima agent
	 */
	void Learn(const PHVector& NextState, float Consequence);
	/**
	 * Use for change parameter backup path
	 * @param PathBackup is path string mode of backup parameter file will be generate or download.
	 */
	void SetPathParameterBackupFiles(const std::string& PathBackup);
	/**
	 * Use for change parameter backup path
	 * @param PathBackup is path string mode of backup parameter file will be generate or download.
	 */
	void SetPathExperienceReplayFiles(const std::string& PathBackup);
	/**
	 * Use for paste or receive tunable parameter from another network like weight and bias to this network.
	 * @param SourceNetwork is source of parameter data network which will be copy and paste to this network.
	 */
	void ReceiveTunableParameter(const PH_Cate_AdvancedSAC& SourceNetwork);

	/**
	 * Use for transfer tunable parameter like weight and bias to destination action module network
	 * @param DestinationNetwork is destination of copy parameter data. so parameter data from this network will be copy and paste to destination network.
	 */
	void TransferTunableParameter(PH_Cate_AdvancedSAC& DestinationNetwork);

	/**
	 * Use for copy tunable parameter from source to this network using polyak averaging
	 * @param Source is source parameter data network which parameter will be copy and paste it smoothly to this network
	 * @param Alpha is how large or small data will be transfer or copy
	 */
	void SoftCopyReceive(const PH_Cate_AdvancedSAC& Source, float Alpha);
	//Command for storing parameter data and write it to memory storage
	void StoreAndWriteParameterMemory();
	//Command for load and read parameter data and replay buffer memory from file on storage. CAN'T USE FOR INITIALIZATION SO EXECUTE THIS AFTER INIT
	void LoadBackupDataMemory();
	//Use for reset variable that use for reinforcement learning like Reward etc
	void ResetReinforcementLearningParameter();
	//Use for setup clipping parameter data
	void SetClippingParameter(float WeightClip, float BiasClip);
	//Set stochastic agent
	void SetAsStochastic(bool bIsStochastic,int ForHowManyIteration);
	//Getter for current process neuron
	PH_ProcessTypeNeuron GetCurrentProcessNeuron() const { return CurrentProcess; }
	//Getter for current process neuron in string form
	std::string GetCurrentProcessNeuronStr() const { return ProcessTypeNeuronToString(CurrentProcess); }
	//Getter total iteration
	int GetTotalIteration() const { return TotalIteration; }
	//Set the name of this agent
	void SetAgentName(const std::string& NewAgentName) { this->AgentNames = NewAgentName; }

	//Get total loss from actor policy network
	float GetLossActorPolicy() const;
	//Get total mean loss from critic
	float GetMeanLossCritic() const;
	//Get total trainable parameters from this layer
	int GetTotalNumberParameters() const;
};
#pragma endregion




#endif
