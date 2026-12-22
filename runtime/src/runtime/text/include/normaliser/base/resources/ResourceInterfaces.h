#pragma once

#include <string>

namespace normaliser {

class Money {
 public:
  virtual ~Money() = default;
  virtual std::string ExpandCurrency(const std::string& text) const = 0;
};

class Date {
 public:
  virtual ~Date() = default;
  virtual std::string ExpandDate(const std::string& text) const = 0;
  virtual std::string ExpandMonth(const std::string& text) const = 0;
  virtual std::string ExpandDecade(const std::string& text) const = 0;
};

class Time {
 public:
  virtual ~Time() = default;
  virtual std::string Normalise(const std::string& text) const = 0;
};

class Units {
 public:
  virtual ~Units() = default;
  virtual std::string ExpandUnits(const std::string& text) const = 0;
};

class Telephone {
 public:
  virtual ~Telephone() = default;
  virtual std::string ExpandPhone(const std::string& text) const = 0;
};

class Ranges {
 public:
  virtual ~Ranges() = default;
  virtual std::string ExpandRanges(const std::string& text) const = 0;
};

class Book {
 public:
  virtual ~Book() = default;
  virtual std::string ExpandBook(const std::string& text) const = 0;
};

class Electronic {
 public:
  virtual ~Electronic() = default;
  virtual std::string ExpandUrl(const std::string& text) const = 0;
};

}
