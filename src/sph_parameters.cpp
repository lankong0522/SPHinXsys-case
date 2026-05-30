#include "sph_parameters.hpp"

// --------------------------
// Constructor
// --------------------------
template <typename Kernel, typename Index>
SPH_Parameters<Kernel, Index>::SPH_Parameters(const std::string& _filename_parameter)
    : filename_parameter(_filename_parameter),
    margin(Kernel(0.1)), lengthScale(Kernel(1.0)) {
import(); // Read SPH_Parameters from the file
}

// --------------------------
// Import SPH_Parameters from file
// --------------------------
template <typename Kernel, typename Index>
bool SPH_Parameters<Kernel, Index>::import() {
    try {
        std::ifstream file(filename_parameter);
        if (!file.is_open())
            throw std::runtime_error("failed to open file: " + filename_parameter);

        std::map<std::string, std::string> variables;
        std::string line;

        while (getline(file, line)) {
            line = trim(line);
            if (line.empty()) continue;

            // Remove inline comments
            size_t comment_pos = line.find("//");
            if (comment_pos != std::string::npos) {
                line = trim(line.substr(0, comment_pos));
                if (line.empty()) continue;
            }
            // ---------------------------
            // General parameters
            // ---------------------------

            size_t sep = line.find_last_of(" \t");
            if (sep != std::string::npos) {
                std::string value = trim(line.substr(0, sep));
                std::string name = trim(line.substr(sep + 1));
                if (!value.empty() && !name.empty()) {
                    variables[name] = value;
                }
            }

        }

        file.close();

        // Set default values for missing SPH_Parameters
        setVariableIfNotFound<std::string>(variables, "filename_input_inlet", filename_input_inlet);
        setVariableIfNotFound<std::string>(variables, "filename_input_outlet", filename_input_outlet);
        setVariableIfNotFound<std::string>(variables, "filename_input_fluid", filename_input_fluid);
        setVariableIfNotFound<std::string>(variables, "filename_input_solid", filename_input_solid);
        setDefaultValueIfNotFound<Kernel>(variables, "gridMargin", margin, 0.1);
        setDefaultValueIfNotFound<Kernel>(variables, "lengthScale", lengthScale, 1.0);

    }
    catch (const std::exception& e) {
        throw std::runtime_error(std::string("SPH_Parameters::import: ") + e.what());
        return false;
    }

    return true;
}

// --------------------------
// Helper trim function
// --------------------------
template <typename Kernel, typename Index>
std::string SPH_Parameters<Kernel, Index>::trim(const std::string& s) {
    std::size_t begin = 0;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin])))
        ++begin;
    std::size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1])))
        --end;
    return s.substr(begin, end - begin);
}

// --------------------------
// Token parsing
// --------------------------
template <typename Kernel, typename Index>
bool SPH_Parameters<Kernel, Index>::getNextToken(const std::string& str,
    std::size_t& pos,
    std::string& token) {
    token.clear();
    while (pos < str.size() && (std::isspace(static_cast<unsigned char>(str[pos])) || str[pos] == ','))
        ++pos;
    if (pos >= str.size()) return false;
    while (pos < str.size() && !std::isspace(static_cast<unsigned char>(str[pos])) && str[pos] != ',') {
        token.push_back(str[pos]);
        ++pos;
    }
    return !token.empty();
}

// --------------------------
// Parse array
// --------------------------
template <typename Kernel, typename Index>
template <typename ArrayType>
std::enable_if_t<is_std_array<ArrayType>::value, void>
SPH_Parameters<Kernel, Index>::parseArray(const std::string& str, ArrayType& arr) {
    std::size_t N = ArrayType::size();
    std::size_t pos = 0;
    std::string token;

    for (std::size_t i = 0; i < N; ++i) {
        if (getNextToken(str, pos, token)) {
            std::stringstream ss(token);
            ss >> arr[i];
            if (ss.fail())
                throw std::invalid_argument("Failed to parse array element: " + token);
        }
        else {
            arr[i] = Kernel{};
        }
    }
}

// --------------------------
// Convert string to variable
// --------------------------
template <typename Kernel, typename Index>
template <typename T>
void SPH_Parameters<Kernel, Index>::stringToVariable(const std::string& str, T& variable) {
    if constexpr (std::is_arithmetic_v<T>) {
        parseScalar(str, variable);
    }
    else if constexpr (is_std_array<T>::value) {
        parseArray(str, variable);
    }
    else if constexpr (std::is_same_v<T, std::string>) {
        variable = str;
    }
    else {
        static_assert(std::is_arithmetic_v<T> || is_std_array<T>::value,
            "stringToVariable does not support this type.");
    }
}

// --------------------------
// Set variable helpers
// --------------------------
template <typename Kernel, typename Index>
template <typename T>
void SPH_Parameters<Kernel, Index>::setVariableIfNotFound(
    std::map<std::string, std::string>& variables,
    const std::string& name,
    T& variable) {
    auto it = variables.find(name);
    if (it != variables.end()) {
        stringToVariable(it->second, variable);
    }
    else {
        throw std::runtime_error("Missing required parameter: " + name);
    }
}

template <typename Kernel, typename Index>
template <typename T>
void SPH_Parameters<Kernel, Index>::setDefaultValueIfNotFound(
    std::map<std::string, std::string>& variables,
    const std::string& name,
    T& variable,
    const T& default_value) {
    auto it = variables.find(name);
    if (it != variables.end()) {
        stringToVariable(it->second, variable);
    }
    else {
        variable = default_value;
    }
}

template <typename Kernel, typename Index>
template <typename T>
void SPH_Parameters<Kernel, Index>::parseScalar(const std::string& str, T& variable) {
    std::stringstream ss(str);
    ss >> variable;
    if (ss.fail() || !ss.eof()) {
        throw std::invalid_argument("Failed to parse scalar: " + str);
    }
}

template class SPH_Parameters<float, int>;
template class SPH_Parameters<double, int>;
template class SPH_Parameters<float, size_t>;
template class SPH_Parameters<double, size_t>;