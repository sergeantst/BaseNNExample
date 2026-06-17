#pragma once

#ifndef PH_INF_BACKUPINTERFACE_H
#define PH_INF_BACKUPINTERFACE_H

#include "../Libraries/DLPH_Core.h"
#include "ctime"
#include "iostream"
#include "chrono"
#include "fstream"
#include "filesystem"

#define DAYS 86400 //convert 1 days to 86400 seconds
#define WEEK 604800 //convert 1 week to 6004800 seconds
#define PHReplayBufferMemSize 30000 //memory size, must be have minimum 2 zeroes in behind like 102400; 51200 or 256000
#define PHReplayWriteMem 500 //how many memory can be write as backup
#define ExponentPER 0.8f

enum class  PH_Architecture
{
	LongShortTerm, MinimalGate, DNN
};

inline std::string  ConvArch(PH_Architecture Type)
{
	switch(Type)
	{
	case PH_Architecture::LongShortTerm:
		return std::string("LongShortTerm");
		break;
	case PH_Architecture::MinimalGate:
		return std::string("MinimalGate");
		break;
	case PH_Architecture::DNN:
		return std::string("DNN");
		break;
	}
	return "";
}

inline PH_Architecture  ConvStrToArch(std::string Str)
{
	if(Str.find("LongShortTerm")!=-1)
	{
		return PH_Architecture::LongShortTerm;
	} elif (Str.find("MinimalGate") != -1)
	{
		return PH_Architecture::MinimalGate;
	}elif (Str.find("DNN") != -1)
	{
		return PH_Architecture::DNN;
	} 
	return PH_Architecture::LongShortTerm;
}

namespace MemorySystem {
	struct  PHExperienceMemory;
	
	//Convert from decimal to char
	inline char reVal(int num)
	{
		if (num >= 0 && num <= 9)
			return static_cast<char>(num + '0');
		else
			return static_cast<char>(num - 10 + 'A');
	}

	// Utility function to reverse a string
	inline void StringRev(char* str)
	{
		const int len = static_cast<int>(strlen(str));
		for (int i = 0; i < len / 2; i++)
		{
			char temp = str[i];
			str[i] = str[len - i - 1];
			str[len - i - 1] = temp;
		}
	}

	//Convert char to decimal
	inline int val(char c)
	{
		if (c >= '0' && c <= '9')
			return static_cast<int>(c - '0');
		else
			return static_cast<int>(c - 'A' + 10);
	}

	inline int toDecimal(std::string str, int base)
	{
		const int len = static_cast<int>(str.length());
		int power = 1; // Initialize power of base
		int num = 0;  // Initialize result

		// Decimal equivalent is str[len-1]*1 +
		// str[len-2]*base + str[len-3]*(base^2) + ...
		for (int i = len - 1; i >= 0; i--)
		{
			// A digit in input number must be
			// less than number's base
			if (val(str[i]) >= base)
			{
				printf("Invalid Number");
				return -1;
			}

			num += val(str[i]) * power;
			power = power * base;
		}
		return num;
	}

	inline int FindString(std::string &Data,const std::string ElementToFind)
	{
		return static_cast<int>(Data.find(ElementToFind));
	}

	inline bool ContainsString(std::string &Data,const std::string ElementToFind)
	{
		return Data.find(ElementToFind) != -1;
	}

	template<class T>
	int FindVector(std::vector<T> &BatchData,const T& ElementToFind)
	{
		// Get the iterator of first occurrence
		// of given element in vector
		auto it = std::find(BatchData.begin(), BatchData.end(), ElementToFind);

		if (it != BatchData.end())
		{
			return distance(BatchData.begin(), it);
		}
		return -1;
	}

	template<class T>
	bool ContainsVector(std::vector<T> &BatchData,const T& Element)
	{
		// Get the iterator of first occurrence
		// of given element in vector
		auto it = std::find(BatchData.begin(), BatchData.end(),Element);
		return it != BatchData.end();
	}

	//Calculate how many find element appears on data between starting and ending point
	inline int CalculateHowMany(std::string Data, std::string FindElement, int StartingPoint, int EndingPoint)
	{
		if(Data.length()>FindElement.length() && FindElement.length()>0)
		{
			static int Total = 0;
			//Reset counter to 0
			Total = 0;
			for(int i=StartingPoint;i<(EndingPoint-FindElement.length());i++)
			{
				std::string Test;
				for(int c=i;c<(i+FindElement.length());c++)
				{
					Test.push_back(Data[c]);
				}
				//Check if result is same
				if(Test==FindElement)
				{
					Total += 1;
				}
				Test.clear();
			}
			return Total;
		}
		return 0;
	}

	//Convert string to number where ; and \n will be consider to separator
	template<class T>
	std::vector<T> StringToVectorNumber(std::string Data, int Start, int End);

	//Convert string to number where ; and \n will be consider to separator, Just return first number only
	float StringToSingleNumber(std::string Data, int Start, int End);

	class PH_Kamus
	{
		//10 based number to 24 based number
		std::string ToQuadravigesimal(int Decimal);
		//24 based number to 10 based number
		int FromQuadravigesimal(std::string Quadravigesimal);
		//Modulated phase from non modulated to modulated
		int ModulatedPhase(int NativeNumber);
		//Demodulated phase from modulated to non modulated number
		int DemodulatedPhase(int ModulatedNumber);
	public:
		//Use for encrypted physical memory cell to file
		int Encrypted(PHExperienceMemory MemoryCell);
		//Use for decrypted file to physical cell
		PHExperienceMemory Decrypted();
	};


	//Substance data represent long term memory data for experience replay (88 byte)
	struct PHExperienceMemory
	{
		PHExperienceMemory();
		//State data which input to network
		PHVector InputState;
		//The best action 
		int Action;
		//Consequence which get after take action
		float Consequence;
		//State data model after take action
		PHVector NextState;
		//Priority come from Temporal Difference Error
		float TDError_Prior;
		//True if this substance has filled
		bool bHaveSaveData=false;
		//Fill by system when this cell get TD error
		float ProbabilityPrior = 0.0f;

		//For delete all data in this cell
		void ClearCell();

		//Copy operator
		PHExperienceMemory& operator=(const PHExperienceMemory& Data)
		{
			InputState = Data.InputState;
			NextState = Data.NextState;
			Action = Data.Action;
			TDError_Prior = Data.TDError_Prior;
			Consequence = Data.Consequence;
			bHaveSaveData = Data.bHaveSaveData;
			ProbabilityPrior = Data.ProbabilityPrior;
			return *this;
		}
	};

	//MarkSign is mark that use for sign section in file eg "Combine 1" 
	 void UpdateExperience(PHExperienceMemory& MemoryItem, const std::string NameFile, const std::string MarkSign);
	//MarkSign is mark that use for sign section in file eg "Combine 1" 
	 PHExperienceMemory LoadExperienceFromFile(std::string NameFile, const std::string MarkSign);

	inline PHExperienceMemory::PHExperienceMemory()
	{
		InputState = {};
		NextState = {};
		Action = -1;
		TDError_Prior = 1e-20f;
		Consequence = 0.0f;
		bHaveSaveData = false;
		ProbabilityPrior = 0.0f;
	}

	inline void PHExperienceMemory::ClearCell()
	{
		InputState.Clear();
		Action = -1;
		Consequence = 0.0f;
		TDError_Prior = 1e-20f;
		NextState.Clear();
		bHaveSaveData = false;
		ProbabilityPrior = 0.0f;
	}


	/**
	 * -------------------------------------------------------------------------------------------------------------------
	 */
	//Use for saving last parameter memory from Dueling RQN network
	struct  PHParameterMemory
	{
	private:
		//Save path location of storage
		std::string PathNameFiles;
		//Name of AI agent
		std::string NameAgent;
		//Name of block in the brain eg: "Target Block Net"
		std::string BlockName;
		//Name of network in the block eg "Value Module Net"
		std::string NetworkName;
		//Neuron ID
		int NeuronID;

		std::vector<PHMatrix2D> HiddenWeightMember;
		std::vector<PHMatrix2D> InputWeightMember;
		std::vector<PHVector> BiasesMember;
		PH_Architecture TypeArchitectureMemory;

	public:
		PHParameterMemory();
		//Set how much iterate for write data from memory to disk
		int IterationForWritingFile=4;
		
		//Initialize type of memory architecture based on neuron architecture. NOT FOR ATTENTION MODULE. CALL InitForAttentionModule instead
		void Init(PH_Architecture Type,const std::string &PathNameFile, const std::string &NameOfAgent, const std::string &BlockNames, const std::string &NetworkNames, const int NeuronIDNum);
		//Use for store parameter to memory. This method use for LSTM or MGU layer based
		void StoreParameter(const std::vector<PHMatrix2D> &HiddenWeight,const std::vector<PHMatrix2D> &InputWeight,const std::vector<PHVector> &Biases);
		//Use for store parameter to memory. This method only use for Attention Module
		void StoreParameter(const std::vector<PHMatrix2D> &Weights,const std::vector<PHVector> &Biases);
		//Use for store parameter to memory. Use for DNN 
		void StoreParameter(const PHMatrix2D &InputWeight,const PHVector &Bias);

		//Use for get parameter from memory.First tuple for hidden weight,second tuple for input weight and third tuple for biases 
		std::tuple<std::vector<PHMatrix2D>, std::vector<PHMatrix2D>, std::vector<PHVector>,PH_Architecture> DownloadParameter(const std::string& PathNameFile, const std::string &NameOfAgent, const std::string &BlockNames, const std::string &NetworkNames, const int NeuronIDNum);
		//Use for get parameter from memory for DNN. First tuple is weight and second tuple is bias
		std::tuple<PHMatrix2D, PHVector,PH_Architecture> DownloadParameterForDNN(const std::string &PathNameFile, const std::string &NameOfAgent, const std::string &BlockNames, const std::string &NetworkNames, const int NeuronIDNum);

		std::vector<PHMatrix2D> GetHiddenWeight() { return HiddenWeightMember; }
		std::vector<PHMatrix2D> GetInputWeight() { return InputWeightMember; }
		std::vector<PHVector> GetBiases() { return BiasesMember; }
		PH_Architecture GetTypeArchitecture() const { return TypeArchitectureMemory; }

		void SetHiddenWeight(const std::vector<PHMatrix2D> &HiddenWeight) { this->HiddenWeightMember = HiddenWeight; }
		void SetInputWeight(const std::vector<PHMatrix2D>& InputWeight) { this->InputWeightMember = InputWeight; }
		void SetBiases(const std::vector<PHVector>& Biases) { this->BiasesMember = Biases; }
		void SetTypeArchitecture(const PH_Architecture Type) { this->TypeArchitectureMemory = Type; }

		PHParameterMemory& operator=(const PHParameterMemory& Other);
	};

	//MarkSign is mark that use for sign section in file eg "Network 1" 
	 void UpdateMemoryFile(PHParameterMemory& MemoryCell,const std::string &PathNameFile, const std::string &NameAgent,const std::string &BlockName,const std::string &NetworkName,const int NeuronID);
	//MarkSign is mark that use for sign section in file eg "Network 1" 
	 PHParameterMemory LoadCellFromFile(const std::string &PathNameFile, const std::string &NameAgent, const std::string &BlockName, const std::string &NetworkName, const int NeuronID);
}




//Class represent long term memory interface for backup parameter or for experience replay buffer
class  PHMemoryReplayExperience
{
	//Use for save experience replay
	std::array<MemorySystem::PHExperienceMemory,PHReplayBufferMemSize> ExperienceMemoryModule;

	//Generate random float in range
	static float RandomFloat(float Min, float Max)
	{
		if (Min > Max)
		{
			return (Max + (static_cast<float>(rand()) / (static_cast<float>(RAND_MAX / (Min - Max)))));
		} elif(Min == Max)
		{
			return Min;
		}
		return (Min + (static_cast<float>(rand()) / (static_cast<float>(RAND_MAX / (Max - Min)))));
	}
protected:
	//Call when physical memory has almost full at 97% used
	void PanicClearingMemory();
	//Use for saving experience memory
	void WriteExperienceMemory(MemorySystem::PHExperienceMemory MemoryItem, const std::string& PathNameFile, const std::string& NameAgent,int MemoryID) const;
	//Use for load experience memory
	MemorySystem::PHExperienceMemory ReadExperienceMemory(const std::string& PathNameFile, const std::string& NameAgent,int MemoryID) const;
	//Update priority prob array
	void CalculatePriorityProb();
public:
	//Default Constructor
	PHMemoryReplayExperience();

	/**
	 * Create memory physical object. This use for limbic system memory.
	 * @param InputStates is the source state or initial state before action
	 * @param ActionIndex is index that pick for take action, eg: number 1 mean walk etc
	 * @param TDError is temporal difference error that use as priority
	 * @param Consequence is reward or punishment which create by environment to agent like dopamine effect
	 * @param NextStates is states condition after take action. this also receive from environment
	 */
	void SubmitMemoryExperience(const PHVector &InputStates, int ActionIndex,float TDError,float Consequence,const PHVector& NextStates);

	/*
	* To check whether physical memory save this data or not with parameter input
	* TestInputData. Test Input Data is Input data which throw to check on this memory module
	*/
	bool IsHaveThisExperienced(const PHVector& TestInputData, float ToleranceAccuracy = 0.0f);

	//To finding position from TestInputData parameter
	int FindThisExperienced(const PHVector& TestInputData,float ToleranceAccuracy=0.0f);

	//Find data with parameter data input and return tuple data (Input State,Action,Reward,Next State)
	std::tuple<PHVector,int,float,float,PHVector> FindThisDataAndReturnTuple(const PHVector& TestInputData, float ToleranceAccuracy = 0.0f);
	//Find data with parameter data input and return struct data (Input State,Action,Reward,Next State)
	MemorySystem::PHExperienceMemory FindThisDataAndReturnStruct(const PHVector& TestInputData, float ToleranceAccuracy = 0.0f);
	//Use to get random batch replay memory experience with total based on NumData.Optimal data for search best data for training
	std::vector<MemorySystem::PHExperienceMemory> GetRandomBatchReplayExperience(int NumData,bool bOptimalData) const;
	std::vector<MemorySystem::PHExperienceMemory> GetPrioritizedReplayExperience(int NumData) const;

	//Use for overwrite action if input state exist on experience replay or will create new memory cell
	bool OverwriteActionOnly(const PHVector& TestInputState, int NewAction);
	//Use for overwrite next state if input state exist on experience replay or will create new memory cell
	bool OverwriteNextStateOnly(const PHVector& TestInputState,const PHVector& NewNextState);
	//This function use for monitoring memory cell state. Whether in good or bad condition cell
	void MonitoringMemoryCell();

	//Save or backup experience memory replay to file
	void SaveExperienceMemoryToFile(const std::string& PathNameFile, const std::string& NameAgent);
	//Load or read data experience memory replay from file
	void LoadExperienceMemoryFromFile(const std::string& PathNameFile, const std::string& NameAgent);

	//MarkSign is mark that use for sign section in file eg "Network 1" 
	void SaveParameterToFile(MemorySystem::PHParameterMemory& MemoryCell, const std::string& PathNameFile, const std::string& NameAgent, const std::string& BlockName, const std::string& NetworkName, const int NeuronID);
	//MarkSign is mark that use for sign section in file eg "Network 1" 
	MemorySystem::PHParameterMemory LoadParameterMemFromFile(const std::string& PathNameFile, const std::string& NameAgent, const std::string& BlockName, const std::string& NetworkName, const int NeuronID);
#pragma region Measurements
	//Calculate total empty space in physical memory. this result in cell measurement not in bytes
	int TotalEmptySpaceMemoryExperience() const;
	//Size of empty size in bytes from Experience Memory
	int TotalEmptyExperienceMemoryBytes();
	//Size of used size in bytes from Experience Memory
	int TotalUsedExperienceMemoryBytes();
	//Size of used experience memory
	int TotalUsedExperienceMemory() const;
	//Converting bytes to binary megabytes. 1 MB binary = 1024 KB binary
	float ConvertBytesToMB_Binary(int Bytes);
	//Converting bytes to binary megabytes. 1 GB binary = 1024 MB binary
	float ConvertBytesToGB_Binary(int Bytes);
#pragma endregion
};



#endif
