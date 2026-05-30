#pragma once
#include <array>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <stdexcept>
#include <vector>
#include <type_traits>
#include <sstream>
#include "dataStruct.hpp"

// --------------------------
// Array type checking
// --------------------------
template <typename T>
struct is_std_array : std::false_type {};

template <typename T, std::size_t N>
struct is_std_array<std::array<T, N>> : std::true_type {};

template <typename Kernel>
struct is_std_array<Array4<Kernel>> : std::true_type {};

// --------------------------
// SPH_Parameters class
// --------------------------
template <typename Kernel, typename Index = int>
class SPH_Parameters {
public:
    // Required SPH_Parameters for SPH simulation
    Kernel margin;                         // Margin for grid spacing
    Kernel lengthScale;                    // Length scale for simulation

    std::string filename_input_inlet;     // Filename for inlet geometry (STL)
    std::string filename_input_outlet;    // Filename for outlet geometry (STL)
    std::string filename_input_fluid;     // Filename for fluid region geometry (STL)
    std::string filename_input_solid;

private:
    std::string filename_parameter;       // Filename for the parameter file

public:
    // Constructor that takes the parameter file path
    explicit SPH_Parameters(const std::string& _filename_parameter);

private:
    // Method to import SPH_Parameters from the file
    bool import();

    // Helper functions
    std::string trim(const std::string& s);
    bool getNextToken(const std::string& str, std::size_t& pos, std::string& token);

    // Template methods to parse scalar and array types
    template <typename ArrayType>
    std::enable_if_t<is_std_array<ArrayType>::value, void>
    parseArray(const std::string& str, ArrayType& arr);

    template <typename T>
    void parseScalar(const std::string& str, T& variable);

    template <typename T>
    void stringToVariable(const std::string& str, T& variable);

    // Methods to set default values if not found in the SPH_Parameters
    template <typename T>
    void setDefaultValueIfNotFound(std::map<std::string, std::string>& variables,
                                   const std::string& name, T& variable,
                                   const T& default_value);

    template <typename T>
    void setVariableIfNotFound(std::map<std::string, std::string>& variables,
                               const std::string& name, T& variable);
};
