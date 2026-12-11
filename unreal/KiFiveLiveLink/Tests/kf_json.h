// kf_json.h - minimal JSON reader for the test suite (reads protocol/testvectors/vectors.json).
// Supports objects, arrays, strings (with escapes incl. \uXXXX), numbers, true/false/null.
// No exceptions: Parse() returns false on malformed input.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace kfjson
{

struct Value
{
	enum class Kind
	{
		Null,
		Bool,
		Number,
		String,
		Array,
		Object
	};
	Kind kind = Kind::Null;
	bool boolean = false;
	double number = 0.0;
	std::string text;
	std::vector<Value> items;                              // Array
	std::vector<std::string> keys;                         // Object keys, in document order
	std::vector<Value> values;                             // Object values (parallel to keys)

	bool IsNull() const { return kind == Kind::Null; }
	bool IsNumber() const { return kind == Kind::Number; }
	bool IsString() const { return kind == Kind::String; }
	bool IsArray() const { return kind == Kind::Array; }
	bool IsObject() const { return kind == Kind::Object; }

	// Defined after the class: Value must be complete before its vectors are used (C++20 libstdc++).
	const Value& operator[](const std::string& Key) const;
	const Value& operator[](std::size_t Index) const;
	bool Has(const std::string& Key) const;
	std::size_t Size() const { return kind == Kind::Array ? items.size() : keys.size(); }
};

/** Object member lookup; returns a static Null value when absent. */
inline const Value& Value::operator[](const std::string& Key) const
{
	for (std::size_t I = 0; I < keys.size(); ++I)
	{
		if (keys[I] == Key)
		{
			return values[I];
		}
	}
	static const Value Missing;
	return Missing;
}

inline const Value& Value::operator[](std::size_t Index) const
{
	static const Value Missing;
	return Index < items.size() ? items[Index] : Missing;
}

inline bool Value::Has(const std::string& Key) const
{
	for (const std::string& K : keys)
	{
		if (K == Key)
		{
			return true;
		}
	}
	return false;
}

class Parser
{
public:
	explicit Parser(const std::string& InText) : Text(InText) {}

	bool Parse(Value& Out)
	{
		SkipWs();
		if (!ParseValue(Out, 0))
		{
			return false;
		}
		SkipWs();
		return Pos == Text.size();
	}

private:
	const std::string& Text;
	std::size_t Pos = 0;

	void SkipWs()
	{
		while (Pos < Text.size() && (Text[Pos] == ' ' || Text[Pos] == '\n' || Text[Pos] == '\r' || Text[Pos] == '\t'))
		{
			++Pos;
		}
	}

	bool Literal(const char* Word)
	{
		std::size_t I = 0;
		while (Word[I] != '\0')
		{
			if (Pos + I >= Text.size() || Text[Pos + I] != Word[I])
			{
				return false;
			}
			++I;
		}
		Pos += I;
		return true;
	}

	static void AppendUtf8(std::string& Out, std::uint32_t Cp)
	{
		if (Cp < 0x80u)
		{
			Out.push_back(static_cast<char>(Cp));
		}
		else if (Cp < 0x800u)
		{
			Out.push_back(static_cast<char>(0xC0u | (Cp >> 6u)));
			Out.push_back(static_cast<char>(0x80u | (Cp & 0x3Fu)));
		}
		else if (Cp < 0x10000u)
		{
			Out.push_back(static_cast<char>(0xE0u | (Cp >> 12u)));
			Out.push_back(static_cast<char>(0x80u | ((Cp >> 6u) & 0x3Fu)));
			Out.push_back(static_cast<char>(0x80u | (Cp & 0x3Fu)));
		}
		else
		{
			Out.push_back(static_cast<char>(0xF0u | (Cp >> 18u)));
			Out.push_back(static_cast<char>(0x80u | ((Cp >> 12u) & 0x3Fu)));
			Out.push_back(static_cast<char>(0x80u | ((Cp >> 6u) & 0x3Fu)));
			Out.push_back(static_cast<char>(0x80u | (Cp & 0x3Fu)));
		}
	}

	bool Hex4(std::uint32_t& Out)
	{
		if (Pos + 4u > Text.size())
		{
			return false;
		}
		Out = 0;
		for (int I = 0; I < 4; ++I)
		{
			const char C = Text[Pos++];
			Out <<= 4u;
			if (C >= '0' && C <= '9')
			{
				Out |= static_cast<std::uint32_t>(C - '0');
			}
			else if (C >= 'a' && C <= 'f')
			{
				Out |= static_cast<std::uint32_t>(C - 'a' + 10);
			}
			else if (C >= 'A' && C <= 'F')
			{
				Out |= static_cast<std::uint32_t>(C - 'A' + 10);
			}
			else
			{
				return false;
			}
		}
		return true;
	}

	bool ParseString(std::string& Out)
	{
		if (Pos >= Text.size() || Text[Pos] != '"')
		{
			return false;
		}
		++Pos;
		Out.clear();
		while (Pos < Text.size())
		{
			const char C = Text[Pos++];
			if (C == '"')
			{
				return true;
			}
			if (C != '\\')
			{
				Out.push_back(C);
				continue;
			}
			if (Pos >= Text.size())
			{
				return false;
			}
			const char E = Text[Pos++];
			switch (E)
			{
			case '"': Out.push_back('"'); break;
			case '\\': Out.push_back('\\'); break;
			case '/': Out.push_back('/'); break;
			case 'b': Out.push_back('\b'); break;
			case 'f': Out.push_back('\f'); break;
			case 'n': Out.push_back('\n'); break;
			case 'r': Out.push_back('\r'); break;
			case 't': Out.push_back('\t'); break;
			case 'u':
			{
				std::uint32_t Cp = 0;
				if (!Hex4(Cp))
				{
					return false;
				}
				if (Cp >= 0xD800u && Cp <= 0xDBFFu)
				{
					std::uint32_t Lo = 0;
					if (!Literal("\\u") || !Hex4(Lo) || Lo < 0xDC00u || Lo > 0xDFFFu)
					{
						return false;
					}
					Cp = 0x10000u + ((Cp - 0xD800u) << 10u) + (Lo - 0xDC00u);
				}
				AppendUtf8(Out, Cp);
				break;
			}
			default: return false;
			}
		}
		return false;
	}

	bool ParseValue(Value& Out, int Depth)
	{
		if (Depth > 64 || Pos >= Text.size())
		{
			return false;
		}
		const char C = Text[Pos];
		if (C == '{')
		{
			++Pos;
			Out.kind = Value::Kind::Object;
			SkipWs();
			if (Pos < Text.size() && Text[Pos] == '}')
			{
				++Pos;
				return true;
			}
			while (true)
			{
				SkipWs();
				std::string Key;
				if (!ParseString(Key))
				{
					return false;
				}
				SkipWs();
				if (Pos >= Text.size() || Text[Pos] != ':')
				{
					return false;
				}
				++Pos;
				SkipWs();
				Value Member;
				if (!ParseValue(Member, Depth + 1))
				{
					return false;
				}
				Out.keys.push_back(std::move(Key));
				Out.values.push_back(std::move(Member));
				SkipWs();
				if (Pos < Text.size() && Text[Pos] == ',')
				{
					++Pos;
					continue;
				}
				if (Pos < Text.size() && Text[Pos] == '}')
				{
					++Pos;
					return true;
				}
				return false;
			}
		}
		if (C == '[')
		{
			++Pos;
			Out.kind = Value::Kind::Array;
			SkipWs();
			if (Pos < Text.size() && Text[Pos] == ']')
			{
				++Pos;
				return true;
			}
			while (true)
			{
				SkipWs();
				Value Item;
				if (!ParseValue(Item, Depth + 1))
				{
					return false;
				}
				Out.items.push_back(std::move(Item));
				SkipWs();
				if (Pos < Text.size() && Text[Pos] == ',')
				{
					++Pos;
					continue;
				}
				if (Pos < Text.size() && Text[Pos] == ']')
				{
					++Pos;
					return true;
				}
				return false;
			}
		}
		if (C == '"')
		{
			Out.kind = Value::Kind::String;
			return ParseString(Out.text);
		}
		if (Literal("true"))
		{
			Out.kind = Value::Kind::Bool;
			Out.boolean = true;
			return true;
		}
		if (Literal("false"))
		{
			Out.kind = Value::Kind::Bool;
			Out.boolean = false;
			return true;
		}
		if (Literal("null"))
		{
			Out.kind = Value::Kind::Null;
			return true;
		}
		// Number: strtod handles the JSON grammar (and the round-trip of Python's repr floats).
		const char* Begin = Text.c_str() + Pos;
		char* End = nullptr;
		const double D = std::strtod(Begin, &End);
		if (End == Begin)
		{
			return false;
		}
		Pos += static_cast<std::size_t>(End - Begin);
		Out.kind = Value::Kind::Number;
		Out.number = D;
		return true;
	}
};

inline bool Parse(const std::string& Text, Value& Out)
{
	Parser P(Text);
	return P.Parse(Out);
}

}  // namespace kfjson
