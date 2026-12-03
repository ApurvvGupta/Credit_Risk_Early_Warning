FROM mcr.microsoft.com/dotnet/sdk:8.0 AS build
WORKDIR /src

COPY CreditRiskClient.csproj ./
RUN dotnet restore CreditRiskClient.csproj

COPY . ./
RUN dotnet publish CreditRiskClient.csproj -c Release -o /app/publish --no-restore

FROM mcr.microsoft.com/dotnet/runtime:8.0 AS runtime
WORKDIR /app

COPY --from=build /app/publish ./
COPY applications.csv ./applications.csv

ENV CREDIT_RISK_API_URL=http://api:8000

ENTRYPOINT ["dotnet", "CreditRiskClient.dll"]
