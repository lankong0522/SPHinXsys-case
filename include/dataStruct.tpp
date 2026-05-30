#pragma once

#include <algorithm>
#include <cmath>
#include <ostream>

template <typename Kernel>
inline Array4<Kernel>::Array4(Kernel scalar) {
    data.fill(scalar);
}

template <typename Kernel>
inline Array4<Kernel>::Array4(std::initializer_list<Kernel> list) {
    if (list.size() > 4) {
        throw std::invalid_argument("Array4::Array4: initializer_list size must not exceed 4");
    }

    std::size_t i = 0;
    for (auto it = list.begin(); it != list.end(); ++it, ++i) {
        data[i] = *it;
    }
    for (; i < 4; ++i) {
        data[i] = Kernel{};
    }
}

template <typename Kernel>
inline Array4<Kernel>::Array4(Kernel x, Kernel y, Kernel z, Kernel w)
    : data{x, y, z, w} {
}

template <typename Kernel>
inline Array4<Kernel>::Array4(const std::array<Kernel, 4>& arr)
    : data(arr) {
}

template <typename Kernel>
inline Kernel& Array4<Kernel>::operator[](std::size_t i) noexcept {
    return data[i];
}

template <typename Kernel>
inline const Kernel& Array4<Kernel>::operator[](std::size_t i) const noexcept {
    return data[i];
}

template <typename Kernel>
inline Kernel& Array4<Kernel>::at(std::size_t i) {
    if (i >= 4) {
        throw std::out_of_range("Array4::at: index out of range");
    }
    return data[i];
}

template <typename Kernel>
inline const Kernel& Array4<Kernel>::at(std::size_t i) const {
    if (i >= 4) {
        throw std::out_of_range("Array4::at const: index out of range");
    }
    return data[i];
}

template <typename Kernel>
inline Kernel& Array4<Kernel>::x() noexcept {
    return data[0];
}

template <typename Kernel>
inline const Kernel& Array4<Kernel>::x() const noexcept {
    return data[0];
}

template <typename Kernel>
inline Kernel& Array4<Kernel>::y() noexcept {
    return data[1];
}

template <typename Kernel>
inline const Kernel& Array4<Kernel>::y() const noexcept {
    return data[1];
}

template <typename Kernel>
inline Kernel& Array4<Kernel>::z() noexcept {
    return data[2];
}

template <typename Kernel>
inline const Kernel& Array4<Kernel>::z() const noexcept {
    return data[2];
}

template <typename Kernel>
inline Kernel& Array4<Kernel>::w() noexcept {
    return data[3];
}

template <typename Kernel>
inline const Kernel& Array4<Kernel>::w() const noexcept {
    return data[3];
}

template <typename Kernel>
inline Kernel* Array4<Kernel>::dataPtr() noexcept {
    return data.data();
}

template <typename Kernel>
inline const Kernel* Array4<Kernel>::dataPtr() const noexcept {
    return data.data();
}

template <typename Kernel>
inline constexpr std::size_t Array4<Kernel>::size() noexcept {
    return 4;
}

template <typename Kernel>
inline void Array4<Kernel>::fill(Kernel value) noexcept {
    data.fill(value);
}

template <typename Kernel>
inline Array4<Kernel>& Array4<Kernel>::operator+=(const Array4<Kernel>& other) noexcept {
    data[0] += other.data[0];
    data[1] += other.data[1];
    data[2] += other.data[2];
    data[3] += other.data[3];
    return *this;
}

template <typename Kernel>
inline Array4<Kernel>& Array4<Kernel>::operator+=(Kernel scalar) noexcept {
    data[0] += scalar;
    data[1] += scalar;
    data[2] += scalar;
    data[3] += scalar;
    return *this;
}

template <typename Kernel>
inline Array4<Kernel>& Array4<Kernel>::operator-=(const Array4<Kernel>& other) noexcept {
    data[0] -= other.data[0];
    data[1] -= other.data[1];
    data[2] -= other.data[2];
    data[3] -= other.data[3];
    return *this;
}

template <typename Kernel>
inline Array4<Kernel>& Array4<Kernel>::operator-=(Kernel scalar) noexcept {
    data[0] -= scalar;
    data[1] -= scalar;
    data[2] -= scalar;
    data[3] -= scalar;
    return *this;
}

template <typename Kernel>
inline Array4<Kernel>& Array4<Kernel>::operator*=(const Array4<Kernel>& other) noexcept {
    data[0] *= other.data[0];
    data[1] *= other.data[1];
    data[2] *= other.data[2];
    data[3] *= other.data[3];
    return *this;
}

template <typename Kernel>
inline Array4<Kernel>& Array4<Kernel>::operator*=(Kernel scalar) noexcept {
    data[0] *= scalar;
    data[1] *= scalar;
    data[2] *= scalar;
    data[3] *= scalar;
    return *this;
}

template <typename Kernel>
inline Array4<Kernel>& Array4<Kernel>::operator/=(const Array4<Kernel>& other) noexcept {
    data[0] /= other.data[0];
    data[1] /= other.data[1];
    data[2] /= other.data[2];
    data[3] /= other.data[3];
    return *this;
}

template <typename Kernel>
inline Array4<Kernel>& Array4<Kernel>::operator/=(Kernel scalar) noexcept {
    data[0] /= scalar;
    data[1] /= scalar;
    data[2] /= scalar;
    data[3] /= scalar;
    return *this;
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator+() const noexcept {
    return *this;
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator-() const noexcept {
    return Array4<Kernel>{-data[0], -data[1], -data[2], -data[3]};
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator+(const Array4<Kernel>& other) const noexcept {
    return Array4<Kernel>{
        data[0] + other.data[0],
        data[1] + other.data[1],
        data[2] + other.data[2],
        data[3] + other.data[3]
    };
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator+(Kernel scalar) const noexcept {
    return Array4<Kernel>{
        data[0] + scalar,
        data[1] + scalar,
        data[2] + scalar,
        data[3] + scalar
    };
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator-(const Array4<Kernel>& other) const noexcept {
    return Array4<Kernel>{
        data[0] - other.data[0],
        data[1] - other.data[1],
        data[2] - other.data[2],
        data[3] - other.data[3]
    };
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator-(Kernel scalar) const noexcept {
    return Array4<Kernel>{
        data[0] - scalar,
        data[1] - scalar,
        data[2] - scalar,
        data[3] - scalar
    };
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator*(const Array4<Kernel>& other) const noexcept {
    return Array4<Kernel>{
        data[0] * other.data[0],
        data[1] * other.data[1],
        data[2] * other.data[2],
        data[3] * other.data[3]
    };
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator*(Kernel scalar) const noexcept {
    return Array4<Kernel>{
        data[0] * scalar,
        data[1] * scalar,
        data[2] * scalar,
        data[3] * scalar
    };
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator/(const Array4<Kernel>& other) const noexcept {
    return Array4<Kernel>{
        data[0] / other.data[0],
        data[1] / other.data[1],
        data[2] / other.data[2],
        data[3] / other.data[3]
    };
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::operator/(Kernel scalar) const noexcept {
    return Array4<Kernel>{
        data[0] / scalar,
        data[1] / scalar,
        data[2] / scalar,
        data[3] / scalar
    };
}

template <typename Kernel>
inline bool Array4<Kernel>::operator==(const Array4<Kernel>& other) const noexcept {
    return data[0] == other.data[0] &&
           data[1] == other.data[1] &&
           data[2] == other.data[2] &&
           data[3] == other.data[3];
}

template <typename Kernel>
inline bool Array4<Kernel>::operator!=(const Array4<Kernel>& other) const noexcept {
    return !(*this == other);
}

template <typename Kernel>
inline bool Array4<Kernel>::nearlyEqual(const Array4<Kernel>& other, Kernel epsilon) const noexcept {
    static_assert(std::is_floating_point<Kernel>::value,
                  "Array4::nearlyEqual requires floating-point Kernel");

    return std::fabs(data[0] - other.data[0]) <= epsilon &&
           std::fabs(data[1] - other.data[1]) <= epsilon &&
           std::fabs(data[2] - other.data[2]) <= epsilon &&
           std::fabs(data[3] - other.data[3]) <= epsilon;
}

template <typename Kernel>
inline Kernel Array4<Kernel>::dot(const Array4<Kernel>& other) const noexcept {
    return data[0] * other.data[0] +
           data[1] * other.data[1] +
           data[2] * other.data[2] +
           data[3] * other.data[3];
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::cross(const Array4<Kernel>& other) const noexcept {
    return Array4<Kernel>{
        data[1] * other.data[2] - data[2] * other.data[1],
        data[2] * other.data[0] - data[0] * other.data[2],
        data[0] * other.data[1] - data[1] * other.data[0],
        Kernel{}
    };
}

template <typename Kernel>
inline Kernel Array4<Kernel>::length_square() const noexcept {
    static_assert(std::is_floating_point<Kernel>::value,
                  "Array4::length_square requires floating-point Kernel");
    return dot(*this);
}

template <typename Kernel>
inline Kernel Array4<Kernel>::length() const noexcept {
    return static_cast<Kernel>(std::sqrt(length_square()));
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::normalized() const noexcept {
    const Kernel invLen = Kernel(1) / length();
    return (*this) * invLen;
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::normalizedSafe() const {
    const Kernel len2 = length_square();
    if (len2 == Kernel{}) {
        throw std::runtime_error("Array4::normalizedSafe: zero-length vector cannot be normalized");
    }
    const Kernel invLen = Kernel(1) / static_cast<Kernel>(std::sqrt(len2));
    return (*this) * invLen;
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::zero() noexcept {
    return Array4<Kernel>(Kernel{});
}

template <typename Kernel>
inline Array4<Kernel> Array4<Kernel>::one() noexcept {
    return Array4<Kernel>(Kernel(1));
}

template <typename Kernel>
inline Array4<Kernel> operator+(Kernel scalar, const Array4<Kernel>& arr) noexcept {
    return arr + scalar;
}

template <typename Kernel>
inline Array4<Kernel> operator-(Kernel scalar, const Array4<Kernel>& arr) noexcept {
    return Array4<Kernel>{
        scalar - arr[0],
        scalar - arr[1],
        scalar - arr[2],
        scalar - arr[3]
    };
}

template <typename Kernel>
inline Array4<Kernel> operator*(Kernel scalar, const Array4<Kernel>& arr) noexcept {
    return arr * scalar;
}

template <typename Kernel>
inline Array4<Kernel> operator/(Kernel scalar, const Array4<Kernel>& arr) noexcept {
    return Array4<Kernel>{
        scalar / arr[0],
        scalar / arr[1],
        scalar / arr[2],
        scalar / arr[3]
    };
}

template <typename Kernel>
inline std::ostream& operator<<(std::ostream& os, const Array4<Kernel>& arr) {
    os << "("
       << arr[0] << ", "
       << arr[1] << ", "
       << arr[2] << ", "
       << arr[3] << ")";
    return os;
}

template <typename K, typename I>
inline HexahedronCell<K, I>::HexahedronCell(const std::array<I, 8>& idx,
                                            const std::array<K, 8>& vals) noexcept
    : pointIndex(idx), pointValue(vals) {
}

template <typename K, typename I>
inline HexahedronCell<K, I>::HexahedronCell(std::initializer_list<I> idx,
                                            std::initializer_list<K> vals) {
    if (idx.size() != 8) {
        throw std::invalid_argument("HexahedronCell::HexahedronCell: idx initializer_list size must be 8");
    }
    if (vals.size() != 8) {
        throw std::invalid_argument("HexahedronCell::HexahedronCell: vals initializer_list size must be 8");
    }

    std::copy_n(idx.begin(), 8, pointIndex.begin());
    std::copy_n(vals.begin(), 8, pointValue.begin());
}
