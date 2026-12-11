// KiFiveConnection.cpp - ConnectionString parsing/formatting, see KiFiveConnection.h.
#include "KiFiveConnection.h"

#include <cstddef>

namespace kifive
{
namespace connection
{
namespace connection_detail
{

bool IsSpace(char C) { return C == ' ' || C == '\t' || C == '\r' || C == '\n'; }

std::string Trim(const std::string& S)
{
	std::size_t Begin = 0;
	std::size_t End = S.size();
	while (Begin < End && IsSpace(S[Begin]))
	{
		++Begin;
	}
	while (End > Begin && IsSpace(S[End - 1u]))
	{
		--End;
	}
	return S.substr(Begin, End - Begin);
}

std::string Unquote(const std::string& S)
{
	if (S.size() >= 2u && S.front() == '"' && S.back() == '"')
	{
		return S.substr(1u, S.size() - 2u);
	}
	return S;
}

std::string LowerAscii(const std::string& S)
{
	std::string Out(S);
	for (char& C : Out)
	{
		if (C >= 'A' && C <= 'Z')
		{
			C = static_cast<char>(C - 'A' + 'a');
		}
	}
	return Out;
}

bool ParsePort(const std::string& Text, std::uint16_t& Out)
{
	if (Text.empty() || Text.size() > 5u)
	{
		return false;
	}
	unsigned long Value = 0;
	for (char C : Text)
	{
		if (C < '0' || C > '9')
		{
			return false;
		}
		Value = Value * 10u + static_cast<unsigned long>(C - '0');
	}
	if (Value < 1u || Value > 65535u)
	{
		return false;
	}
	Out = static_cast<std::uint16_t>(Value);
	return true;
}

void SetError(std::string* Error, const std::string& Message)
{
	if (Error != nullptr)
	{
		*Error = Message;
	}
}

}  // namespace connection_detail

bool IsValidIPv4(const std::string& Text)
{
	int Parts = 0;
	std::size_t I = 0;
	while (true)
	{
		std::size_t Digits = 0;
		unsigned Value = 0;
		while (I < Text.size() && Text[I] >= '0' && Text[I] <= '9')
		{
			Value = Value * 10u + static_cast<unsigned>(Text[I] - '0');
			++Digits;
			++I;
			if (Digits > 3u)
			{
				return false;
			}
		}
		if (Digits == 0u || Value > 255u)
		{
			return false;
		}
		++Parts;
		if (I == Text.size())
		{
			return Parts == 4;
		}
		if (Text[I] != '.' || Parts == 4)
		{
			return false;
		}
		++I;
	}
}

bool ParseConnectionString(const std::string& Text, ConnectionConfig& Out, std::string* Error)
{
	using namespace connection_detail;
	Out = ConnectionConfig();
	ConnectionConfig Result;
	std::string S = Trim(Text);
	if (S.size() >= 2u && S.front() == '(' && S.back() == ')')
	{
		S = Trim(S.substr(1u, S.size() - 2u));
	}
	if (S.empty())
	{
		return true;
	}

	if (S.find('=') == std::string::npos)
	{
		// Shorthands: "port", "ip", "ip:port".
		const std::string Value = Unquote(S);
		const std::size_t Colon = Value.rfind(':');
		if (Colon != std::string::npos)
		{
			const std::string Ip = Trim(Value.substr(0, Colon));
			const std::string Port = Trim(Value.substr(Colon + 1u));
			if (!IsValidIPv4(Ip))
			{
				SetError(Error, "invalid IPv4 bind address '" + Ip + "'");
				return false;
			}
			if (!ParsePort(Port, Result.port))
			{
				SetError(Error, "invalid port '" + Port + "' (expected 1..65535)");
				return false;
			}
			Result.bind_address = Ip;
		}
		else if (IsValidIPv4(Value))
		{
			Result.bind_address = Value;
		}
		else if (!ParsePort(Value, Result.port))
		{
			SetError(Error, "cannot parse '" + Value + "' as a port or an IPv4 address");
			return false;
		}
		Out = Result;
		return true;
	}

	std::size_t Start = 0;
	while (Start <= S.size())
	{
		std::size_t Sep = S.find_first_of(";,", Start);
		if (Sep == std::string::npos)
		{
			Sep = S.size();
		}
		const std::string Item = Trim(S.substr(Start, Sep - Start));
		Start = Sep + 1u;
		if (Item.empty())
		{
			continue;
		}
		const std::size_t Eq = Item.find('=');
		if (Eq == std::string::npos)
		{
			SetError(Error, "expected key=value, got '" + Item + "'");
			return false;
		}
		const std::string Key = LowerAscii(Trim(Item.substr(0, Eq)));
		const std::string Value = Unquote(Trim(Item.substr(Eq + 1u)));
		if (Key == "port")
		{
			if (!ParsePort(Value, Result.port))
			{
				SetError(Error, "invalid port '" + Value + "' (expected 1..65535)");
				return false;
			}
		}
		else if (Key == "bindaddress" || Key == "bind" || Key == "address" || Key == "ip")
		{
			if (!IsValidIPv4(Value))
			{
				SetError(Error, "invalid IPv4 bind address '" + Value + "'");
				return false;
			}
			Result.bind_address = Value;
		}
		// Unknown keys are ignored on purpose (forward compatibility of saved presets).
	}
	Out = Result;
	return true;
}

std::string FormatConnectionString(const ConnectionConfig& Config)
{
	return "Port=" + std::to_string(static_cast<unsigned>(Config.port)) + ";BindAddress=" + Config.bind_address;
}

std::string CanonicalIPv4(const std::string& Text)
{
	if (!IsValidIPv4(Text))
	{
		return std::string();
	}
	std::string Out;
	unsigned Value = 0;
	for (char C : Text)
	{
		if (C == '.')
		{
			Out += std::to_string(Value);
			Out += '.';
			Value = 0;
		}
		else
		{
			Value = Value * 10u + static_cast<unsigned>(C - '0');
		}
	}
	Out += std::to_string(Value);
	return Out;
}

bool SameEndpoint(const ConnectionConfig& A, const ConnectionConfig& B)
{
	if (A.port != B.port)
	{
		return false;
	}
	const std::string BindA = CanonicalIPv4(A.bind_address);
	return !BindA.empty() && BindA == CanonicalIPv4(B.bind_address);
}

int FindReusableSource(const std::vector<ExistingSource>& Sources, const ConnectionConfig& Wanted)
{
	for (std::size_t I = 0; I < Sources.size(); ++I)
	{
		if (Sources[I].active && SameEndpoint(Sources[I].endpoint, Wanted))
		{
			return static_cast<int>(I);
		}
	}
	return -1;
}

}  // namespace connection
}  // namespace kifive
