#property strict

double V33NormalizeVolume(double volume)
{
   double min_volume=SymbolInfoDouble(_Symbol,SYMBOL_VOLUME_MIN);
   double max_volume=SymbolInfoDouble(_Symbol,SYMBOL_VOLUME_MAX);
   double step=SymbolInfoDouble(_Symbol,SYMBOL_VOLUME_STEP);

   if(step<=0.0 || min_volume<=0.0 || max_volume<=0.0)
      return 0.0;

   if(volume<min_volume)
      return 0.0;

   volume=MathMin(max_volume,volume);
   volume=MathFloor(volume/step)*step;

   if(volume<min_volume)
      return 0.0;

   return NormalizeDouble(volume,8);
}

double V33VolumeForRisk(
   double entry_price,
   double stop_price,
   double risk_fraction
)
{
   if(entry_price<=0.0 || stop_price<=0.0 || risk_fraction<=0.0)
      return 0.0;

   double risk_distance=MathAbs(entry_price-stop_price);
   if(risk_distance<=0.0)
      return 0.0;

   double equity=AccountInfoDouble(ACCOUNT_EQUITY);
   double risk_cash=equity*risk_fraction;

   double tick_size=SymbolInfoDouble(_Symbol,SYMBOL_TRADE_TICK_SIZE);
   double tick_value_loss=SymbolInfoDouble(_Symbol,SYMBOL_TRADE_TICK_VALUE_LOSS);

   if(tick_size<=0.0 || tick_value_loss<=0.0)
      return 0.0;

   double loss_per_lot=(risk_distance/tick_size)*tick_value_loss;
   if(loss_per_lot<=0.0)
      return 0.0;

   return V33NormalizeVolume(risk_cash/loss_per_lot);
}

bool V33RiskWithinHardCap(double entry_price,double stop_price,double volume)
{
   if(entry_price<=0.0 || stop_price<=0.0 || volume<=0.0)
      return false;

   double distance=MathAbs(entry_price-stop_price);
   double tick_size=SymbolInfoDouble(_Symbol,SYMBOL_TRADE_TICK_SIZE);
   double tick_value_loss=SymbolInfoDouble(_Symbol,SYMBOL_TRADE_TICK_VALUE_LOSS);

   if(distance<=0.0 || tick_size<=0.0 || tick_value_loss<=0.0)
      return false;

   double projected_loss=(distance/tick_size)*tick_value_loss*volume;
   double equity=AccountInfoDouble(ACCOUNT_EQUITY);

   return equity>0.0 && projected_loss<=equity*0.01+0.01;
}
